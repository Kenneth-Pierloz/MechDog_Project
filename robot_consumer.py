"""Shared by robot_bridge.py and mock_robot.py: take commands and stops off the broker.

Two threads with their own AMQP connection: the stop listener keeps working while
the command thread waits for a running movement.
"""
import threading
import time
from collections.abc import Callable

from pika.exceptions import AMQPError
from pydantic import ValidationError

from config import COMMAND_MAX_AGE_SECONDS, COMMAND_QUEUE, ROBOT_ID, STATUS_QUEUE, STOP_QUEUE
from messaging import declare_queues, open_connection, publish
from models import RobotCommand, RobotStatus, utc_now

RECONNECT_SECONDS = 2


def validate_command(body: bytes) -> RobotCommand:
    command = RobotCommand.model_validate_json(body)
    if command.robot_id != ROBOT_ID:
        raise ValueError("Wrong robot ID")
    if command.created_at.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")
    age = (utc_now() - command.created_at).total_seconds()
    if not -2 <= age <= COMMAND_MAX_AGE_SECONDS:
        raise ValueError("Expired or future-dated command")
    return command


class RobotConsumer:
    def __init__(self, execute: Callable[[RobotCommand], RobotStatus | None],
                 stop: Callable[[], None]):
        self._execute = execute
        self._stop = stop
        self._stop_listener_ready = threading.Event()

    def run(self) -> None:
        threading.Thread(target=self._listen_for_stops, daemon=True).start()
        try:
            self._consume_forever(COMMAND_QUEUE, self._on_command)
        except KeyboardInterrupt:
            print("\nConsumer stopped.")

    def handle(self, body: bytes) -> RobotStatus | None:
        """Validate and execute one command; None if the message is unreadable or the reply got lost."""
        try:
            command = validate_command(body)
        except ValidationError as error:
            print("Dropped invalid command:", error.errors()[0]["msg"])
            return None
        except ValueError as error:
            command = RobotCommand.model_validate_json(body)
            return self._rejected(command, str(error))
        if command.is_move and not self._stop_listener_ready.is_set():
            return self._rejected(command, "Emergency-stop listener is offline")
        return self._execute(command)

    @staticmethod
    def _rejected(command: RobotCommand, reason: str) -> RobotStatus:
        return RobotStatus(command_id=command.command_id, robot_id=ROBOT_ID,
                           status="rejected", detail=reason)

    def _on_command(self, channel, method, _properties, body: bytes) -> None:
        # Ack first: after a crash a movement must not be redelivered and run twice.
        channel.basic_ack(method.delivery_tag)
        status = self.handle(body)
        if status is not None:
            publish(channel, STATUS_QUEUE, status.model_dump_json().encode())

    def _on_stop(self, channel, method, _properties, _body: bytes) -> None:
        # Any message on this queue means stop, whatever its content.
        print("EMERGENCY STOP")
        self._stop()
        channel.basic_ack(method.delivery_tag)

    def _listen_for_stops(self) -> None:
        self._consume_forever(STOP_QUEUE, self._on_stop, self._stop_listener_ready)

    @staticmethod
    def _consume_forever(queue: str, callback, ready: threading.Event | None = None) -> None:
        while True:
            try:
                connection = open_connection()
                try:
                    channel = connection.channel()
                    declare_queues(channel)
                    channel.basic_qos(prefetch_count=1)
                    channel.basic_consume(queue=queue, on_message_callback=callback)
                    print(f"Listening on {queue}")
                    if ready:
                        ready.set()
                    channel.start_consuming()
                finally:
                    if ready:
                        ready.clear()
                    if connection.is_open:
                        connection.close()
            except (AMQPError, OSError) as error:
                print(f"Broker connection lost ({error!r}); retrying in {RECONNECT_SECONDS} s")
                time.sleep(RECONNECT_SECONDS)

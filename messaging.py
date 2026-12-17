"""AMQP layer: commands, statuses and the separate emergency-stop queue.

Run one hunt per dog: the status queue is fixed and not meant for competing readers.
"""
import time

import pika

from config import (AMQP_URL, COMMAND_QUEUE, ROBOT_ID, STATUS_QUEUE,
                    STATUS_TIMEOUT_SECONDS, STOP_QUEUE)
from models import RobotAction, RobotCommand, RobotStatus


def open_connection() -> pika.BlockingConnection:
    return pika.BlockingConnection(pika.URLParameters(AMQP_URL))


def declare_queues(channel) -> None:
    # Arguments of the first two queues equal those of the lesson example,
    # so an existing broker volume keeps working.
    channel.queue_declare(queue=COMMAND_QUEUE, durable=True,
                          arguments={"x-message-ttl": 10000, "x-max-length": 1})
    channel.queue_declare(queue=STATUS_QUEUE, durable=True,
                          arguments={"x-message-ttl": 30000, "x-max-length": 100})
    channel.queue_declare(queue=STOP_QUEUE, durable=True,
                          arguments={"x-message-ttl": 10000, "x-max-length": 10})


def publish(channel, queue: str, body: bytes) -> None:
    """Publish through the default exchange; raises if the queue does not exist."""
    channel.confirm_delivery()
    channel.basic_publish(
        exchange="", routing_key=queue, mandatory=True, body=body,
        properties=pika.BasicProperties(content_type="application/json", delivery_mode=2),
    )


def wait_for_status(connection, channel, command_id: str, timeout_s: float) -> RobotStatus:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        method, _, body = channel.basic_get(queue=STATUS_QUEUE, auto_ack=True)
        if method is None:
            connection.process_data_events(time_limit=0.02)
            continue
        try:
            status = RobotStatus.model_validate_json(body)
        except ValueError:
            continue
        # A late status of an earlier command must never pass for this one.
        if status.command_id == command_id and status.robot_id == ROBOT_ID:
            return status
    return RobotStatus(command_id=command_id, robot_id=ROBOT_ID, status="unknown",
                       detail="No status before timeout; the dog may have moved")


def send_action(action: RobotAction, timeout_s: float = STATUS_TIMEOUT_SECONDS) -> RobotStatus:
    """Send one action and wait for its status. Never resends."""
    connection = open_connection()
    try:
        channel = connection.channel()
        declare_queues(channel)
        command = RobotCommand(robot_id=ROBOT_ID, **action.model_dump())
        publish(channel, COMMAND_QUEUE, command.model_dump_json().encode())
        return wait_for_status(connection, channel, command.command_id, timeout_s)
    finally:
        connection.close()


def send_stop() -> None:
    """Emergency stop. Does not pass through the LLM, the hunt or the command queue."""
    connection = open_connection()
    try:
        channel = connection.channel()
        declare_queues(channel)
        publish(channel, STOP_QUEUE, b'{"stop": true}')
    finally:
        connection.close()

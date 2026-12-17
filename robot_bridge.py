"""Translate AMQP commands into UDP for the ESP32. Never run together with mock_robot.py."""
import socket
import time
from uuid import uuid4

from pydantic import ValidationError

from config import ROBOT_ID, ROBOT_IP, ROBOT_UDP_PORT, UDP_TIMEOUT_SECONDS
from models import DogReply, RobotCommand, RobotStatus, SensorReading
from robot_consumer import RobotConsumer

STOP_ATTEMPTS = 5
STOP_REPLY_SECONDS = 0.3


def to_udp_message(command: RobotCommand) -> str:
    name = command.action.upper()
    return name if command.duration_s is None else f"{name}:{command.duration_s:.2f}"


def exchange(message: str, timeout_s: float) -> DogReply:
    """Send one UDP request and return the reply carrying the same id."""
    request_id = uuid4().hex[:8]
    deadline = time.monotonic() + timeout_s
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.connect((ROBOT_IP, ROBOT_UDP_PORT))  # The OS now drops other senders.
        udp.send(f"{request_id} {message}".encode())
        while (remaining := deadline - time.monotonic()) > 0:
            udp.settimeout(remaining)
            try:
                reply = DogReply.model_validate_json(udp.recv(512))
            except ValidationError:
                continue
            if reply.id == request_id:
                return reply
    raise TimeoutError("UDP timeout")


def execute(command: RobotCommand) -> RobotStatus:
    status = RobotStatus(command_id=command.command_id, robot_id=ROBOT_ID, status="unknown")
    try:
        reply = exchange(to_udp_message(command), UDP_TIMEOUT_SECONDS)
    except TimeoutError:
        status.detail = "UDP timeout: the dog may have moved; do not resend"
    except OSError as error:
        status.detail = f"UDP error: {error}"
    else:
        status.status = "acknowledged" if reply.ok else "failed"
        status.outcome = None if reply.result == "error" else reply.result
        status.detail = reply.detail
        status.moved_s = reply.moved_s
        status.sensors = SensorReading(distance_cm=reply.distance_cm, upright=reply.upright)
    print(f"{to_udp_message(command):18} -> {status.status} {status.outcome or ''} "
          f"{status.sensors.distance_cm} cm {status.detail}")
    return status


def stop() -> None:
    """Unlike a movement, a stop is safe to repeat until the dog confirms it."""
    for _ in range(STOP_ATTEMPTS):
        try:
            exchange("STOP", STOP_REPLY_SECONDS)
        except OSError:  # Includes TimeoutError.
            continue
        print("Stop confirmed by the dog")
        return
    print("!!! STOP NOT CONFIRMED - switch the dog off by hand !!!")


def main() -> None:
    print(f"Bridge to {ROBOT_IP}:{ROBOT_UDP_PORT}")
    RobotConsumer(execute, stop).run()


if __name__ == "__main__":
    main()

"""Translate AMQP commands into UDP for the ESP32. Never run together with mock_robot.py."""
import socket
import time
from uuid import uuid4

from pydantic import ValidationError

from config import ROBOT_ID, ROBOT_IP, ROBOT_UDP_PORT, UDP_TIMEOUT_SECONDS
from models import DogReply, RobotCommand, RobotStatus, SensorReading
from robot_consumer import RobotConsumer

# Wi-Fi loses packets. Sending the same request again is safe, also for a movement:
# the dog recognises the id, executes it once and only repeats its answer.
RESEND_SECONDS = 0.1


def to_udp_message(command: RobotCommand) -> str:
    name = command.action.upper()
    if command.duration_s is None:
        return name
    angle = "" if command.turn_deg is None else f":{command.turn_deg:.0f}"
    clear = ":C" if command.camera_clear else ""
    return f"{name}:{command.duration_s:.2f}{angle}{clear}"


def exchange(message: str, timeout_s: float) -> DogReply:
    """Repeat one UDP request until the reply with the same id arrives."""
    request_id = uuid4().hex[:8]
    deadline = time.monotonic() + timeout_s
    next_send = 0.0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.connect((ROBOT_IP, ROBOT_UDP_PORT))  # The OS now drops other senders.
        while (now := time.monotonic()) < deadline:
            if now >= next_send:
                udp.send(f"{request_id} {message}".encode())
                next_send = now + RESEND_SECONDS
            udp.settimeout(max(min(next_send, deadline) - now, 0.001))
            try:
                reply = DogReply.model_validate_json(udp.recv(512))
            except (TimeoutError, ValidationError):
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
        status.turned_deg = reply.turned_deg
        status.sensors = SensorReading(distance_cm=reply.distance_cm, upright=reply.upright)
    print(f"{to_udp_message(command):18} -> {status.status} {status.outcome or ''} "
          f"{status.sensors.distance_cm} cm {status.detail}")
    return status


def stop() -> None:
    try:
        exchange("STOP", UDP_TIMEOUT_SECONDS)
        print("Stop confirmed by the dog")
    except OSError:  # Includes TimeoutError.
        print("!!! STOP NOT CONFIRMED - switch the dog off by hand !!!")


def main() -> None:
    print(f"Bridge to {ROBOT_IP}:{ROBOT_UDP_PORT}")
    RobotConsumer(execute, stop).run()


if __name__ == "__main__":
    main()

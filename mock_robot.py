"""MockRobot: the simulated dog behind the same queues and camera stream as the real one.

python mock_robot.py                 then run "hunt.py --mock" in another terminal
MOCK_MODE=ok|failed|timeout          simulate errors, as in the lesson example

Never run together with robot_bridge.py.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2

from config import MOCK_HTTP_PORT, ROBOT_ID
from models import RobotCommand, RobotStatus, SensorReading
from robot_consumer import RobotConsumer
from simulator import SimulatedDog

MOCK_MODES = ("ok", "failed", "timeout")
FRAME_SECONDS = 0.05


class MockRobot:
    def __init__(self, dog: SimulatedDog, mode: str = "ok"):
        if mode not in MOCK_MODES:
            raise ValueError(f"MOCK_MODE must be one of {MOCK_MODES}")
        self.dog = dog
        self.mode = mode

    def execute(self, command: RobotCommand) -> RobotStatus | None:
        """None simulates a lost reply: the consumer then publishes nothing."""
        status = RobotStatus(command_id=command.command_id, robot_id=ROBOT_ID,
                             status="acknowledged", outcome="done", detail="simulation")
        if command.action == "reset":
            self.dog.release()
        if command.is_move:
            if self.mode == "failed":
                status.status, status.outcome = "failed", None
                status.detail = "Simulated actuator failure"
                return status
            status.outcome, status.moved_s, status.turned_deg = self.dog.move(
                command.action, command.duration_s, command.turn_deg)
            if self.mode == "timeout":
                return None
        status.sensors = SensorReading(distance_cm=self.dog.distance(), upright=True)
        print(f"{command.action:16} {command.duration_s or '':4} -> {status.outcome}, "
              f"{status.sensors.distance_cm:.0f} cm")
        return status


class MockHttpHandler(BaseHTTPRequestHandler):
    """/stream mimics the ESP32-S3 camera; /arena and /truth only exist for tests."""
    dog: SimulatedDog

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/stream":
            self._stream()
        elif url.path == "/arena":
            query = parse_qs(url.query)
            try:
                self.dog.reset_arena(query["scenario"][0], int(query["seed"][0]))
            except (KeyError, ValueError) as error:
                self.send_error(400, str(error))
                return
            self._json({"ok": True})
        elif url.path == "/truth":
            self._json(self.dog.truth())
        else:
            self.send_error(404)

    def _json(self, data: dict) -> None:
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                _, encoded = cv2.imencode(".jpg", self.dog.render())
                jpeg = encoded.tobytes()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                time.sleep(FRAME_SECONDS)
        except OSError:
            pass  # The viewer closed the stream.

    def log_message(self, *_args) -> None:
        """Keep the terminal readable."""


def start_http_server(dog: SimulatedDog, port: int = MOCK_HTTP_PORT) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (MockHttpHandler,), {"dog": dog})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    dog = SimulatedDog()
    robot = MockRobot(dog, os.getenv("MOCK_MODE", "ok"))
    start_http_server(dog)
    print(f"MockRobot ({robot.mode}), camera: http://127.0.0.1:{MOCK_HTTP_PORT}/stream")
    RobotConsumer(robot.execute, dog.stop).run()


if __name__ == "__main__":
    main()

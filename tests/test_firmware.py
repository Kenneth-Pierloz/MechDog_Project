"""Run the real esp32/main.py on the laptop, with fake hardware and real UDP,
and talk to it through the real bridge code."""
import importlib.util
import socket
import threading
import time
from pathlib import Path

import pytest

import robot_bridge
from models import RobotCommand

FIRMWARE = Path(__file__).resolve().parents[1] / "esp32" / "main.py"


class FakeDog:
    def __init__(self):
        self.moves = []
        self.in_default_pose = False

    def move(self, step, angle):
        self.moves.append((step, angle))
        self.in_default_pose = False

    def set_default_pose(self):
        self.in_default_pose = True

    @property
    def walking(self):
        return bool(self.moves) and self.moves[-1] != (0, 0)


class FakeSonar:
    distance = 100

    def getDistance(self):
        return self.distance

    def setRGB(self, *_args):
        pass


class FakeImu:
    angles = (0, 0)

    def read_angle(self):
        return self.angles


class FakeBuzzer:
    def playTone(self, *_args):
        pass


@pytest.fixture
def dog(monkeypatch):
    """A running firmware loop. Adds the MicroPython clock functions to time."""
    monkeypatch.setattr(time, "ticks_ms", lambda: time.monotonic_ns() // 1_000_000, raising=False)
    monkeypatch.setattr(time, "ticks_diff", lambda a, b: a - b, raising=False)
    monkeypatch.setattr(time, "sleep_ms", lambda ms: time.sleep(ms / 1000), raising=False)
    spec = importlib.util.spec_from_file_location("firmware", FIRMWARE)
    firmware = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(firmware)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    monkeypatch.setattr(robot_bridge, "ROBOT_UDP_PORT", sock.getsockname()[1])
    body = FakeDog()
    server = firmware.DogServer(body, FakeSonar(), FakeBuzzer(), FakeImu(), sock)
    finished = threading.Event()

    def loop():
        while not finished.is_set():
            server.poll()
            time.sleep(0.005)

    thread = threading.Thread(target=loop)
    thread.start()
    yield server
    finished.set()
    thread.join()
    sock.close()


def run(action: str, duration_s: float | None = None):
    return robot_bridge.execute(
        RobotCommand(robot_id="test", action=action, duration_s=duration_s))


def test_move_ends_by_itself_and_reports_sensors(dog):
    status = run("forward", 0.3)
    assert (status.status, status.outcome) == ("acknowledged", "done")
    assert status.moved_s == pytest.approx(0.3, abs=0.1)
    assert status.sensors.distance_cm == 100
    assert status.sensors.upright is True
    assert not dog.dog.walking


@pytest.mark.parametrize("action", ["forward", "turn_left", "turn_right"])
def test_obstacle_interrupts_every_move_that_goes_forward(dog, action):
    threading.Timer(0.2, setattr, (dog.sonar, "distance", 10)).start()
    status = run(action, 2.0)
    assert status.outcome == "obstacle"
    assert status.moved_s < 0.6
    assert not dog.dog.walking


def test_dog_does_not_start_towards_an_obstacle_but_can_back_away(dog):
    dog.sonar.distance = 10
    assert run("forward", 0.5).outcome == "obstacle"
    assert dog.dog.moves == []
    assert run("backward", 0.2).outcome == "done"


def test_silent_sonar_counts_as_obstacle(dog):
    dog.sonar.distance = 0
    status = run("forward", 2.0)
    assert status.outcome == "obstacle"
    assert status.sensors.distance_cm is None


def test_emergency_stop_breaks_off_a_running_move_and_stays_in_force(dog):
    results = []
    walker = threading.Thread(target=lambda: results.append(run("forward", 2.0)))
    walker.start()
    time.sleep(0.3)
    assert dog.dog.walking
    robot_bridge.stop()
    assert not dog.dog.walking
    assert dog.dog.in_default_pose
    walker.join()
    assert results[0].outcome == "stopped"
    assert results[0].moved_s < 1.0

    assert run("forward", 0.2).outcome == "stopped"
    run("reset")
    assert run("forward", 0.2).outcome == "done"


def test_fallen_dog_is_reported(dog):
    dog.imu.angles = (80, 0)
    assert run("sense").sensors.upright is False


def test_firmware_checks_commands_itself(dog):
    assert robot_bridge.exchange("FORWARD:10", 1).ok is False
    assert robot_bridge.exchange("FORWARD:abc", 1).ok is False
    assert robot_bridge.exchange("SALTO:1", 1).ok is False
    assert dog.dog.moves == []


def test_silent_dog_gives_unknown_not_success(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as silent:
        silent.bind(("127.0.0.1", 0))
        monkeypatch.setattr(robot_bridge, "ROBOT_UDP_PORT", silent.getsockname()[1])
        monkeypatch.setattr(robot_bridge, "UDP_TIMEOUT_SECONDS", 0.2)
        assert run("forward", 0.2).status == "unknown"

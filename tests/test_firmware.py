"""Run the real esp32/main.py on the laptop, with fake hardware and real UDP,
and talk to it through the real bridge code."""
import importlib.util
import random
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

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
    """Like the real sensor: asked again too soon, it returns an error value."""
    distance = 100
    asked_at = 0.0

    def getDistance(self):
        previous, self.asked_at = self.asked_at, time.monotonic()
        return self.distance if self.asked_at - previous > 0.05 else 6142.3

    def setRGB(self, *_args):
        pass


class FakeImu:
    angles = (0, 0)

    def read_angle(self):
        return self.angles

    speed = 0.0

    def read_gyro_data(self):
        """Like the real sensor: a small bias, left turns positive."""
        return (0.1, 0.1, self.speed - 0.07)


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


def test_turn_stops_at_the_angle_and_reports_it(dog):
    dog.imu.speed = -100.0      # Turning right.
    reply = robot_bridge.exchange("TURN_RIGHT:2.00:30", 5)
    assert reply.result == "done"
    assert reply.moved_s == pytest.approx(0.3, abs=0.1)
    assert reply.turned_deg == pytest.approx(-30, abs=5)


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


@pytest.mark.parametrize("invalid", [0, 6142.3, 6553.5])
def test_invalid_sonar_counts_as_obstacle(dog, invalid):
    dog.sonar.distance = invalid
    status = run("forward", 2.0)
    assert status.outcome == "obstacle"
    assert status.sensors.distance_cm is None


def test_approach_accepts_silence_but_not_a_short_echo(dog):
    dog.sonar.distance = 6553.5
    assert run("forward", 0.3).outcome == "obstacle"
    assert run("approach", 0.8).outcome == "done"
    threading.Timer(0.4, setattr, (dog.sonar, "distance", 10)).start()
    status = run("approach", 2.0)
    assert status.outcome == "obstacle"
    assert status.moved_s < 1.2
    assert run("approach", 0.3).outcome == "obstacle"
    assert run("forward", 0.3).outcome == "obstacle"


def test_turn_may_rely_on_the_camera_but_not_on_a_short_echo(dog):
    dog.sonar.distance = 6553.5
    assert run("turn_left", 0.3).outcome == "obstacle"
    assert robot_bridge.exchange("TURN_LEFT:0.30:90:C", 5).result == "done"
    assert robot_bridge.exchange("BACK_LEFT:0.30:90:C", 5).result == "done"
    dog.sonar.distance = 10
    assert robot_bridge.exchange("TURN_LEFT:0.30:90:C", 5).result == "obstacle"


def test_sonar_that_falls_silent_stops_a_running_move(dog):
    threading.Timer(0.3, setattr, (dog.sonar, "distance", 6553.5)).start()
    status = run("forward", 2.0)
    assert status.outcome == "obstacle"
    assert status.moved_s < 1.2


@pytest.mark.parametrize("action", ["back_left", "back_right"])
def test_dog_can_turn_away_backward_from_an_obstacle(dog, action):
    dog.sonar.distance = 10
    status = run(action, 0.2)
    assert status.outcome == "done"
    assert dog.dog.moves[0][0] < 0


def test_one_invalid_reading_does_not_stop_a_move(dog):
    threading.Timer(0.3, setattr, (dog.sonar, "distance", 6553.5)).start()
    threading.Timer(0.45, setattr, (dog.sonar, "distance", 100)).start()
    assert run("forward", 1.0).outcome == "done"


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


class LossySocket:
    """Loses half of all packets, in both directions."""

    def __init__(self, sock):
        self.sock = sock
        self.random = random.Random(1)
        self.lost = 0

    def drops(self):
        drop = self.random.random() < 0.5
        self.lost += drop
        return drop

    def recvfrom(self, size):
        packet = self.sock.recvfrom(size)
        if self.drops():
            raise OSError("lost")
        return packet

    def sendto(self, data, address):
        if not self.drops():
            self.sock.sendto(data, address)


def test_lost_packets_never_repeat_or_skip_a_movement(dog):
    dog.sock = LossySocket(dog.sock)
    for _ in range(8):
        assert run("forward", 0.2).outcome == "done"
    assert dog.dog.moves.count((40, 0)) == 8
    assert dog.sock.lost > 8


def test_emergency_stop_gets_through_a_bad_connection(dog):
    dog.sock = LossySocket(dog.sock)
    walker = threading.Thread(target=run, args=("forward", 2.0))
    walker.start()
    time.sleep(0.8)
    started = time.monotonic()
    robot_bridge.stop()
    assert time.monotonic() - started < 1.0
    assert not dog.dog.walking and dog.latched
    walker.join()


def test_wifi_keeps_trying_until_the_hotspot_answers(dog, monkeypatch):
    class Wlan:
        PM_NONE = 0
        attempts = 0
        settings = {}

        def config(self, **settings): self.settings.update(settings)
        def active(self, _on): pass
        def disconnect(self): pass
        def ifconfig(self): return ("10.0.0.2",)
        def isconnected(self): return self.attempts >= 3

        def connect(self, _ssid, _password):
            self.attempts += 1
            if self.attempts == 1:
                raise OSError("Wifi Internal Error")

    wlan = Wlan()
    monkeypatch.setitem(sys.modules, "network",
                        SimpleNamespace(WLAN=lambda _mode: wlan, STA_IF=0))
    monkeypatch.setitem(sys.modules, "wifi_config", SimpleNamespace(SSID="x", PASSWORD="y"))
    monkeypatch.setattr(time, "sleep_ms", lambda _ms: None, raising=False)
    type(dog).poll.__globals__["connect_wifi"]()     # The module is not importable by name.
    assert wlan.attempts == 3
    assert wlan.settings == {"pm": Wlan.PM_NONE}

"""Vision, map and the complete hunt in the simulated arena (no broker, no model)."""
import math

import numpy as np
import pytest

import hunter as hunter_module
from calibration import Calibration
from hunter import EmergencyStopped, Hunter, Look, Mode
from mock_robot import MockRobot
from models import RobotCommand, RobotStatus, SensorReading, VlmDecision
from report import Attempt, RunLog, write_report
from search_map import OBSTACLE, SearchMap
from simulator import SimulatedDog
from vision import box_profile, find_target, is_found
from vlm import VlmCall

CALIBRATION = Calibration()


class SimulatedCamera:
    def __init__(self, dog):
        self.dog = dog

    def fresh_frame(self, _settle_s=0.0):
        return self.dog.render()


class FixedNavigator:
    """A VLM that always gives the same answer, or never a valid one."""

    def __init__(self, *moves):
        self.moves = moves

    def decide(self, _frame, _situation):
        if not self.moves:
            return VlmCall(None, 0.0, error="invalid")
        return VlmCall(VlmDecision(observation="test", target="not_visible",
                                   target_direction="none", moves=list(self.moves)), 0.0)


def make_hunter(dog, folder, navigator=None, mode=Mode.CV, send=None) -> Hunter:
    robot = MockRobot(dog)

    def simulate(action):
        return robot.execute(RobotCommand(robot_id="test", **action.model_dump()))

    return Hunter(SimulatedCamera(dog), send or simulate, navigator, mode,
                  RunLog(folder), CALIBRATION)


def frame_with_block(x: int, bottom: int, size: int = 20) -> np.ndarray:
    frame = np.full((240, 320, 3), 180, np.uint8)
    frame[bottom - size:bottom, x - size // 2:x + size // 2] = (200, 70, 20)
    return frame


# --- Vision ------------------------------------------------------------------

def test_find_target_reports_side_and_height():
    detection = find_target(frame_with_block(x=280, bottom=150), CALIBRATION)
    assert detection.offset == pytest.approx(0.75, abs=0.03)
    assert detection.bottom == pytest.approx(150 / 240, abs=0.02)
    assert not detection.centered


def test_other_colours_are_no_target():
    frame = frame_with_block(x=160, bottom=150)[:, :, ::-1].copy()  # Blue becomes red.
    assert find_target(frame, CALIBRATION) is None
    assert any(math.isfinite(distance) for distance in box_profile(frame, CALIBRATION).values())


def test_found_needs_a_close_and_centred_block():
    assert is_found(find_target(frame_with_block(160, 235), CALIBRATION), CALIBRATION)
    assert not is_found(find_target(frame_with_block(160, 160), CALIBRATION), CALIBRATION)
    assert not is_found(find_target(frame_with_block(290, 235), CALIBRATION), CALIBRATION)


# --- Map ---------------------------------------------------------------------

def test_map_routes_around_an_obstacle():
    search_map = SearchMap(CALIBRATION)
    assert search_map.move_to_point(0, 100) == "forward"
    search_map.grid[6, 7:13] = OBSTACLE
    assert search_map.move_to_point(0, 100) in ("turn_left", "turn_right")


def test_sonar_echo_is_drawn_ahead_of_the_dog():
    search_map = SearchMap(CALIBRATION)
    search_map.looked({0.0: math.inf}, distance_cm=50)
    assert np.argwhere(search_map.grid == OBSTACLE).tolist() == [[8, 10]]


# --- Safety ------------------------------------------------------------------

@pytest.mark.parametrize("distance_cm", [10, None])
def test_vlm_cannot_walk_into_an_obstacle(tmp_path, distance_cm):
    """Whatever the VLM answers, no forward command is sent without free space."""
    sent = []

    def send(action):
        sent.append(action.action)
        return RobotStatus(command_id="x", robot_id="test", status="acknowledged", outcome="done",
                           sensors=SensorReading(distance_cm=distance_cm, upright=True))

    for mode in (Mode.HYBRID, Mode.VLM):
        hunter = make_hunter(SimulatedDog("obstacle"), tmp_path, FixedNavigator("forward"),
                             mode, send)
        assert hunter.run() is False
    assert "backward" in sent
    assert "forward" not in sent


def test_turn_of_the_vlm_survives_the_safe_step_backward(tmp_path):
    hunter = make_hunter(SimulatedDog(), tmp_path, FixedNavigator("turn_left"), Mode.VLM)
    look = Look(np.zeros((240, 320, 3), np.uint8), None,
                SensorReading(distance_cm=18.0, upright=True))
    assert hunter.make_safe(hunter.choose(look), look) == "backward"
    hunter.navigator = FixedNavigator("forward")    # Must not be asked again first.
    hunter.last_move = "backward"
    assert hunter.make_safe(hunter.choose(look), look) == "turn_left"


def test_emergency_stop_ends_the_hunt(tmp_path):
    dog = SimulatedDog("open", speed=1e6)
    hunter = make_hunter(dog, tmp_path)
    dog.stop()
    with pytest.raises(EmergencyStopped):
        hunter.run()


def test_movement_is_not_resent_after_a_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(hunter_module, "MAX_DURATION_S", 0)
    monkeypatch.setattr(hunter_module, "MAX_STEPS", 1)
    sent = []

    def send(action):
        sent.append(action.action)
        status = "unknown" if action.is_move else "acknowledged"
        return RobotStatus(command_id="x", robot_id="test", status=status,
                           sensors=SensorReading(distance_cm=100, upright=True))

    make_hunter(SimulatedDog("open"), tmp_path, send=send).run()
    assert len(sent) == 2 and sent[0] == "sense"


# --- Complete hunt -----------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_finds_a_visible_block(tmp_path, seed):
    dog = SimulatedDog("open", seed, speed=1e6)
    assert make_hunter(dog, tmp_path).run()
    assert dog.truth()["found"]


@pytest.mark.parametrize("navigator", [FixedNavigator(), FixedNavigator("turn_left", "forward")])
def test_finds_a_hidden_block_even_with_a_poor_vlm(tmp_path, navigator):
    found = 0
    for seed in range(5):
        dog = SimulatedDog("obstacle", seed, speed=1e6)
        claimed = make_hunter(dog, tmp_path / str(seed), navigator, Mode.HYBRID).run()
        truth = dog.truth()["found"]
        assert truth or not claimed     # Never a false report.
        found += claimed
    assert found >= 3


def test_report_counts_only_confirmed_finds(tmp_path):
    log = RunLog(tmp_path)
    attempts = [Attempt(1, True, True, 10, log), Attempt(2, True, False, 10, log)]
    text = write_report(tmp_path, "cv", attempts, "test")
    assert "1/2 = 50%" in text
    assert "vals alarm" in text

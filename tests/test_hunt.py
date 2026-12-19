"""Vision, map and the complete hunt in the simulated arena (no broker, no model)."""
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

import hunter as hunter_module
import vision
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

def test_camera_skips_pictures_from_before_the_stop(monkeypatch):
    """Like the real camera: pictures wait in a queue of 4 before they are sent."""
    state = {"moving": True}

    class QueuedCapture:
        def __init__(self, _source):
            self.queue = [1] * 4

        def read(self):
            time.sleep(0.02)
            self.queue.append(1 if state["moving"] else 0)
            return True, np.full((2, 2, 3), self.queue.pop(0), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(vision.cv2, "VideoCapture", QueuedCapture)
    with vision.Camera("test", timeout_s=2) as camera:
        assert camera.next_frame().max() == 1
        state["moving"] = False
        assert camera.next_frame().max() == 1       # Still an old picture.
        assert camera.fresh_frame().max() == 0


def test_find_target_reports_side_and_height():
    detection = find_target(frame_with_block(x=280, bottom=150), CALIBRATION)
    assert detection.offset == pytest.approx(0.75, abs=0.03)
    assert detection.bottom == pytest.approx(150 / 240, abs=0.02)
    assert not detection.centered


def test_other_colours_are_no_target():
    frame = frame_with_block(x=160, bottom=150)[:, :, ::-1].copy()  # Blue becomes red.
    assert find_target(frame, CALIBRATION) is None
    assert any(math.isfinite(distance) for distance in box_profile(frame, CALIBRATION).values())


def test_single_pictures_replace_the_stream_and_survive_an_error():
    jpeg = vision.cv2.imencode(".jpg", np.full((240, 320, 3), 90, np.uint8))[1].tobytes()
    answers = iter([jpeg, b"", b"broken"])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = next(answers, jpeg)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with vision.Camera(f"http://127.0.0.1:{server.server_port}/capture", 10) as camera:
            for _ in range(4):
                assert camera.next_frame().shape == (240, 320, 3)
    finally:
        server.shutdown()
        server.server_close()


def test_blue_above_the_floor_is_no_target():
    assert find_target(frame_with_block(x=160, bottom=25), CALIBRATION) is None


@pytest.mark.parametrize(("width_px", "found"), [(8, True), (2, False), (60, False)])
def test_blue_spot_counts_only_if_it_has_the_size_of_the_target(width_px, found):
    """On the floor at about 1.8 m, where the target is 8 to 16 pixels wide."""
    frame = np.full((240, 320, 3), 180, np.uint8)
    down = math.degrees(math.atan(vision.CAMERA_HEIGHT_CM / 180)) - CALIBRATION.camera_tilt_deg
    row = 120 + round(vision.focal_length(320) * math.tan(math.radians(down)))
    frame[row - 8:row, 160:160 + width_px] = (200, 70, 20)
    assert bool(find_target(frame, CALIBRATION)) is found


def test_tilted_camera_still_measures_the_floor():
    """A block at 30 cm sets the tilt; other distances must then be right as well."""
    frame = np.zeros((240, 320, 3), np.uint8)
    focal, tilt = vision.focal_length(320), 20.0

    def row(distance_cm):
        down = math.degrees(math.atan(vision.CAMERA_HEIGHT_CM / distance_cm))
        return 120 + focal * math.tan(math.radians(down - tilt))

    assert vision.tilt_for(row(30) / 240, 30, frame) == pytest.approx(tilt, abs=0.1)
    tilted = Calibration(camera_tilt_deg=tilt)
    assert vision.floor_distance(row(100), frame, tilted) == pytest.approx(100, abs=3)


def test_found_needs_a_close_and_centred_block():
    assert is_found(find_target(frame_with_block(160, 235), CALIBRATION), CALIBRATION)
    assert not is_found(find_target(frame_with_block(160, 130), CALIBRATION), CALIBRATION)
    assert not is_found(find_target(frame_with_block(300, 235), CALIBRATION), CALIBRATION)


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
    assert any(action.startswith("back_") for action in sent)
    assert "forward" not in sent
    # Nothing guards the back, so never two arcs backward without trying forward.
    moves = [action for action in sent if action != "sense"]
    assert all(not (a == b and a.startswith("back_")) for a, b in zip(moves, moves[1:]))


@pytest.mark.parametrize(("boxes", "move"), [
    ({}, "forward"),                # Free sight: ignore what the drifting map says.
    ({0.0: 20.0}, "detour"),
    ({14.0: 20.0}, "forward"),      # A box beside the line of sight.
])
def test_visible_block_is_approached_in_a_straight_line(tmp_path, boxes, move):
    hunter = make_hunter(SimulatedDog(), tmp_path)
    hunter.map.move_to_point = lambda _angle, _distance: "detour"
    frame = frame_with_block(x=160, bottom=110, size=12)
    look = Look(frame, find_target(frame, CALIBRATION),
                SensorReading(distance_cm=150.0, upright=True), boxes)
    assert hunter.choose(look) == move


@pytest.mark.parametrize(("distance_cm", "boxes", "expected"), [
    (None, {}, "approach"),         # No echo, but a free line of sight to the block.
    (18.0, {}, "turn"),             # A real echo close by always wins.
    (None, {0.0: 20.0}, "turn"),    # A box in the line of sight.
])
def test_silent_sonar_only_allows_walking_to_a_visible_block(tmp_path, distance_cm, boxes, expected):
    hunter = make_hunter(SimulatedDog(), tmp_path)
    frame = frame_with_block(x=160, bottom=110, size=12)
    look = Look(frame, find_target(frame, CALIBRATION),
                SensorReading(distance_cm=distance_cm, upright=True), boxes)
    assert hunter.make_safe(hunter.choose(look), look).startswith(expected)
    empty = Look(frame, None, look.sensors)
    hunter.target_at = None
    assert hunter.make_safe(hunter.choose(empty), empty) != "approach"


@pytest.mark.parametrize(("distance_cm", "expected"), [
    (100.0, ["turn_right", "back_right"]),
    (None, ["back_right", "turn_right"]),       # No room in front: start backward.
])
def test_turn_alternates_until_the_gyro_says_enough(tmp_path, monkeypatch, distance_cm, expected):
    sent = []

    def send(action):
        sent.append(action)
        turned = -min(20, action.turn_deg)
        return RobotStatus(command_id="x", robot_id="test", status="acknowledged",
                           outcome="done", moved_s=2.0, turned_deg=turned)

    monkeypatch.setattr(hunter_module, "TURN_STEP_DEG", 35)
    hunter = make_hunter(SimulatedDog(), tmp_path, send=send)
    look = Look(np.zeros((240, 320, 3), np.uint8), None,
                SensorReading(distance_cm=distance_cm, upright=True))
    hunter.step("turn_right", look)
    assert [action.action for action in sent] == expected
    assert [action.turn_deg for action in sent] == [35, 15]
    assert hunter.map.heading == pytest.approx(90 - 35)


@pytest.mark.parametrize(("aim", "move", "expected"), [
    (-12.0, "turn_right", 12),      # Towards the block: exactly that far.
    (-12.0, "turn_left", 25),       # A detour: a full step.
    (None, "turn_left", 25),
    (0.5, "turn_left", 6),          # Never a turn of 0 degrees.
])
def test_turn_angle(tmp_path, monkeypatch, aim, move, expected):
    monkeypatch.setattr(hunter_module, "TURN_STEP_DEG", 25)
    hunter = make_hunter(SimulatedDog(), tmp_path)
    hunter.aim = aim
    assert hunter.turn_angle(move) == expected


def test_dog_turns_back_to_where_it_last_saw_the_block(tmp_path):
    hunter = make_hunter(SimulatedDog(), tmp_path)
    sensors = SensorReading(distance_cm=150.0, upright=True)
    seen = frame_with_block(x=290, bottom=100)
    assert hunter.choose(Look(seen, find_target(seen, CALIBRATION), sensors)) == "turn_right"
    hunter.map.moved("turn_right", 2.0, turned_deg=-40.0)       # Much too far.
    empty = Look(np.full((240, 320, 3), 180, np.uint8), None, sensors)
    assert hunter.choose(empty) == "turn_left"
    assert hunter.turn_angle("turn_left") == pytest.approx(36, abs=3)   # It also walked.
    hunter.map.moved("turn_left", 0.0, turned_deg=33.0)
    hunter.choose(empty)
    assert hunter.target_at is None     # It should be in view now: search again.


@pytest.mark.parametrize(("moved_s", "stuck"), [(2.0, True), (0.0, False)])
def test_refused_step_is_not_taken_for_being_stuck(tmp_path, moved_s, stuck):
    hunter = make_hunter(SimulatedDog(), tmp_path)
    look = Look(np.full((240, 320, 3), 180, np.uint8), None,
                SensorReading(distance_cm=150.0, upright=True))
    hunter.last_look, hunter.last_move, hunter.last_moved_s = look, "forward", moved_s
    assert hunter.is_stuck(look) is stuck


def test_never_backward_twice_in_a_row_across_looks(tmp_path):
    """The real dog backed into a box: three turns in a row without an echo all
    started backward."""
    sent = []

    def send(action):
        sent.append(action)
        backward = action.action.startswith("back")
        return RobotStatus(command_id="x", robot_id="test", status="acknowledged",
                           outcome="done" if backward else "obstacle",
                           moved_s=2.0 if backward else 0.0,
                           turned_deg=20.0 if backward else None)

    hunter = make_hunter(SimulatedDog(), tmp_path, send=send)
    silent = Look(np.full((240, 320, 3), 180, np.uint8), None,
                  SensorReading(distance_cm=None, upright=True))
    for _ in range(3):
        hunter.step("turn_left", silent)
    moves = [action.action for action in sent]
    assert all(not (a.startswith("back") and b.startswith("back"))
               for a, b in zip(moves, moves[1:])), moves


def test_camera_vouches_for_the_floor_only_when_it_looks_like_the_start(tmp_path):
    sent = []

    def send(action):
        sent.append(action)
        return RobotStatus(command_id="x", robot_id="test", status="acknowledged",
                           outcome="done", moved_s=2.0, turned_deg=25.0)

    hunter = make_hunter(SimulatedDog(), tmp_path, send=send)
    floor = np.full((240, 320, 3), 180, np.uint8)
    hunter.floor = vision.floor_colour(floor)
    silent = SensorReading(distance_cm=None, upright=True)
    hunter.step("turn_left", Look(floor, None, silent,
                                  floor_free=hunter.sees_free_floor(floor, {})))
    assert sent[0].camera_clear
    green_box = np.full((240, 320, 3), (40, 200, 120), np.uint8)
    hunter.last_backward = True
    hunter.step("turn_left", Look(green_box, None, silent,
                                  floor_free=hunter.sees_free_floor(green_box, {})))
    assert not sent[-1].camera_clear


def recording_hunter(tmp_path):
    sent = []

    def send(action):
        sent.append(action)
        return RobotStatus(command_id="x", robot_id="test", status="acknowledged",
                           outcome="done", moved_s=min(action.duration_s, 0.8), turned_deg=8.0)

    return make_hunter(SimulatedDog(), tmp_path, send=send), sent


def test_no_backward_arc_into_a_box_the_map_knows(tmp_path):
    """The real dog backed into the box it had just walked past."""
    hunter, sent = recording_hunter(tmp_path)
    hunter.map.looked({0.0: 30.0}, 30.0)            # A box 30 cm ahead...
    hunter.map.heading += 180                        # ...is now right behind it.
    close = Look(np.full((240, 320, 3), 180, np.uint8), None,
                 SensorReading(distance_cm=20.0, upright=True))
    hunter.step("turn_left", close)
    assert all(not a.action.startswith("back") or a.duration_s <= 0.8 for a in sent)


def test_forward_arc_needs_room_beside_the_beam(tmp_path):
    hunter, sent = recording_hunter(tmp_path)
    look = Look(np.full((240, 320, 3), 180, np.uint8), None,
                SensorReading(distance_cm=60.0, upright=True), boxes={20.0: 25.0})
    hunter.step("turn_left", look)
    assert sent[0].action == "back_left"
    hunter, sent = recording_hunter(tmp_path)
    look = Look(look.frame, None, look.sensors, boxes={-20.0: 25.0})   # Other side: fine.
    hunter.step("turn_left", look)
    assert sent[0].action == "turn_left"


def test_a_step_keeps_a_wide_margin(tmp_path):
    hunter, sent = recording_hunter(tmp_path)
    hunter.step("forward", Look(np.full((240, 320, 3), 180, np.uint8), None,
                                SensorReading(distance_cm=38.0, upright=True)))
    assert hunter.calibration.walk_cm_per_s * sent[0].duration_s <= 38.0 - hunter_module.STEP_MARGIN_CM + 0.5


def test_the_dog_keeps_its_width_clear_of_a_box_corner(tmp_path):
    """The sonar measured 46 cm past the corner of the box: the side of the dog hit it."""
    hunter, sent = recording_hunter(tmp_path)
    hunter.map.looked({8.0: 30.0}, None)              # Corner 4 cm beside the middle.
    look = Look(np.full((240, 320, 3), 180, np.uint8), None,
                SensorReading(distance_cm=60.0, upright=True))
    assert hunter.make_safe("forward", look) != "forward"
    hunter.map.hits.clear()
    hunter.detour = None                              # Another situation.
    hunter.map.looked({40.0: 30.0}, None)             # Well beside the dog: walk on.
    assert hunter.make_safe("forward", look) == "forward"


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


def test_the_search_never_turns_back_to_the_start(tmp_path):
    """The block lies further into the arena: past the obstacle, not behind the dog."""
    hunter, _ = recording_hunter(tmp_path)
    look = Look(np.full((240, 320, 3), 180, np.uint8), None,
                SensorReading(distance_cm=100.0, upright=True))
    hunter.map.heading = 90.0 + 95.0                  # Facing far left already.
    assert hunter.make_safe("turn_left", look) == "turn_right"
    assert hunter.make_safe("turn_right", look) == "turn_right"
    hunter.map.heading = 90.0
    assert hunter.make_safe("turn_left", look) == "turn_left"


def test_the_start_zone_is_no_goal(tmp_path):
    hunter, _ = recording_hunter(tmp_path)
    unseen = hunter.map._unseen_ahead()
    assert not unseen[:7, :].any() and unseen[7:, :].all()


def test_open_floor_without_echo_is_not_blocked(tmp_path):
    """In an open room the sonar hears nothing: the camera decides, with short steps."""
    hunter, _ = recording_hunter(tmp_path)
    floor = np.full((240, 320, 3), 180, np.uint8)
    silent = SensorReading(distance_cm=None, upright=True)
    assert Look(floor, None, silent).blocked
    free = Look(floor, None, silent, floor_free=True)
    assert not free.blocked
    assert hunter.make_safe("forward", free) == "approach"
    assert "no echo" in hunter.situation(free) and "free" in hunter.situation(free)


def test_stuck_check_survives_a_silent_sonar(tmp_path):
    """Crashed on the real dog: free floor without an echo is not blocked any more."""
    hunter, _ = recording_hunter(tmp_path)
    floor = np.full((240, 320, 3), 180, np.uint8)
    hunter.last_move, hunter.last_moved_s = "approach", 1.0
    hunter.last_look = Look(floor, None, SensorReading(distance_cm=80.0, upright=True))
    silent = Look(floor, None, SensorReading(distance_cm=None, upright=True), floor_free=True)
    assert not hunter.is_stuck(silent)
    hunter.last_look = silent
    assert not hunter.is_stuck(Look(floor, None, SensorReading(distance_cm=80.0, upright=True)))


def test_passes_an_obstacle_on_one_side(tmp_path):
    """The real dog swayed left and right in front of the same box for minutes."""
    hunter, _ = recording_hunter(tmp_path)
    frame = np.full((240, 320, 3), 180, np.uint8)
    close = Look(frame, None, SensorReading(distance_cm=34.0, upright=True))
    first = hunter.make_safe("forward", close)
    assert first.startswith("turn_")
    for advice in ("turn_left", "turn_right", "forward", "turn_left", "turn_right"):
        assert hunter.make_safe(advice, close) == first
    clear = Look(frame, None, SensorReading(distance_cm=120.0, upright=True))
    assert hunter.make_safe("forward", clear) == "forward"
    assert hunter.detour is None


def test_stays_inside_the_arena(tmp_path):
    """In an open room the real dog walked out of the arena to the curtains."""
    hunter, _ = recording_hunter(tmp_path)
    open_floor = Look(np.full((240, 320, 3), 180, np.uint8), None,
                      SensorReading(distance_cm=200.0, upright=True))
    assert hunter.make_safe("forward", open_floor) == "forward"
    hunter.map.x, hunter.map.y, hunter.map.heading = 195.0, 80.0, 0.0    # At the right edge.
    assert hunter.make_safe("forward", open_floor) == "turn_left"      # Back to the centre.


def test_only_the_first_move_of_a_vlm_plan_is_used(tmp_path):
    hunter = make_hunter(SimulatedDog(), tmp_path,
                         FixedNavigator("turn_left", "forward", "turn_right"), Mode.HYBRID)
    hunter.map.y = 150.0                                  # Past the start zone.
    hunter.empty_looks = 2                                # The next empty look asks the VLM.
    look = Look(np.full((240, 320, 3), 180, np.uint8), None,
                SensorReading(distance_cm=150.0, upright=True))
    assert hunter.choose(look) == "turn_left"
    assert hunter.vlm_plan == []


def test_heads_for_the_place_behind_the_obstacle_first(tmp_path):
    hunter, _ = recording_hunter(tmp_path)
    frame = np.full((240, 320, 3), 180, np.uint8)
    hunter.sense = lambda: SensorReading(distance_cm=50.0, upright=True)
    hunter.camera = type("C", (), {"fresh_frame": lambda self, s=0: frame})()
    look = hunter.look()
    assert hunter.behind_box == pytest.approx(hunter.map.point(0.0, 90.0))
    assert hunter.choose(look) in ("turn_left", "turn_right")    # Round the box, not into it.


def test_automatic_stop_in_front(tmp_path):
    from hunter import TooClose
    hunter, _ = recording_hunter(tmp_path)
    frame = np.full((240, 320, 3), 180, np.uint8)
    with pytest.raises(TooClose, match="4 cm"):
        hunter.check_front(Look(frame, None, SensorReading(distance_cm=4.0, upright=True)))
    hunter.check_front(Look(frame, None, SensorReading(distance_cm=8.0, upright=True)))
    hunter.check_front(Look(frame, object(), SensorReading(distance_cm=4.0, upright=True)))


def test_series_goes_on_after_an_automatic_stop():
    import hunt
    assert hunt.TooClose.__mro__[1] is hunt.HuntAborted

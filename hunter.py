"""The hunt itself: stop, look, (think), step.

OpenCV and the map steer whenever they know what to do, the VLM is asked when there is
no blue for a while. Safety never depends on the VLM: every move passes make_safe(),
and the dog has its own reflex on top (esp32/main.py).
"""
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from calibration import Calibration
from config import (BACKWARD_STEP_CM, CAMERA_HFOV_DEG, CLEARANCE_CM, FORWARD_STEP_CM, MAX_SECONDS, MAX_STEPS,
                    SETTLE_SECONDS, TURN_STEP_DEG, VLM_EVERY_EMPTY_LOOKS)
from models import MAX_DURATION_S, TURNS, RobotAction, RobotStatus, SensorReading, VlmDecision
from report import RunLog
from search_map import SearchMap
from vision import (Camera, Detection, annotate, box_profile, find_target, floor_distance, is_found,
                    viewing_angle)
from vlm import VlmNavigator

SENSE_ATTEMPTS = 3
NEAR_MARGIN = 0.2           # This close to found_bottom the block could slip under the camera.
MIN_STEP_CM = 5.0
STUCK_DISTANCE_CM = 3.0
MAX_TURN_PARTS = 4
TURN_TOLERANCE_DEG = 4
MIN_TURN_DEG = 6
MAX_AIM_DEG = 60
MIN_PART_S = 0.3            # Shorter than this: the dog could not leave.
STUCK_BOTTOM = 0.02
EXTRA_LOOKS = 2             # A picture can be blurred, and then the colour is too pale.
SIGHT_MARGIN_CM = 10          # The rim of the block itself is no obstacle.
SIGHT_LINE_DEG = 6           # Half the width that must be free to walk straight to the block.


class Mode(StrEnum):
    HYBRID = "hybrid"   # OpenCV and map, plus VLM reasoning
    VLM = "vlm"         # every decision by the VLM (for comparison)
    CV = "cv"           # no VLM at all (for comparison, or when there is no model)


class HuntAborted(Exception):
    """The hunt cannot continue safely."""


class EmergencyStopped(HuntAborted):
    """Someone pressed the emergency stop."""


@dataclass(frozen=True)
class Look:
    frame: np.ndarray
    detection: Detection | None
    sensors: SensorReading
    boxes: dict[float, float] = field(default_factory=dict)    # See box_profile().

    @property
    def blocked(self) -> bool:
        """No valid measurement counts as blocked."""
        distance = self.sensors.distance_cm
        return distance is None or distance <= CLEARANCE_CM


class Hunter:
    def __init__(self, camera: Camera, send: Callable[[RobotAction], RobotStatus],
                 navigator: VlmNavigator | None, mode: Mode, log: RunLog,
                 calibration: Calibration):
        if navigator is None and mode is not Mode.CV:
            raise ValueError(f"Mode {mode} needs a VLM")
        self.camera = camera
        self.send = send
        self.navigator = navigator
        self.mode = mode
        self.log = log
        self.calibration = calibration
        self.map = SearchMap(calibration)
        self.vlm_plan: list[str] = []
        self.escape: list[str] = []     # Fixed moves to get loose; nothing overrules them.
        self.empty_looks = 0
        self.target_at: tuple[float, float] | None = None   # Where the block was last seen.
        self.aim: float | None = None       # Degrees to turn towards the block; left is positive.
        self.last_move: str | None = None
        self.last_moved_s = 0.0           # How long the last command really walked.
        self.last_look: Look | None = None

    # --- Main loop -----------------------------------------------------------

    def run(self) -> bool:
        """Return True if the dog reports the block as found."""
        started = time.monotonic()
        for _ in range(MAX_STEPS):
            if time.monotonic() - started > MAX_SECONDS:
                self.log.event("Tijd op")
                return False
            look = self.look()
            move = self.choose(look)
            if move is None:
                self.command(RobotAction(action="signal_found"))
                self.log.save_frame("gevonden", annotate(look.frame, look.detection))
                return True
            self.step(self.make_safe(move, look), look)
            self.last_look = look
        self.log.event("Maximum aantal stappen bereikt")
        return False

    def look(self) -> Look:
        """The dog stands still here: every earlier command has finished."""
        sensors = self.sense()
        if sensors.upright is False:
            raise HuntAborted("De hond is omgevallen")
        frame = self.camera.fresh_frame(SETTLE_SECONDS)
        detection = find_target(frame, self.calibration)
        for _ in range(EXTRA_LOOKS if self.target_at else 0):
            if detection:
                break
            frame = self.camera.fresh_frame(SETTLE_SECONDS)
            detection = find_target(frame, self.calibration)
        boxes = box_profile(frame, self.calibration)
        self.map.looked(boxes, sensors.distance_cm)
        self.log.look(annotate(frame, detection, boxes), detection, sensors)
        return Look(frame, detection, sensors, boxes)

    # --- Decisions -----------------------------------------------------------

    def choose(self, look: Look) -> str | None:
        """The wanted move, or None when the block has been found."""
        if self.mode is Mode.VLM:
            return self.choose_with_vlm_only(look)
        self.aim = None
        if look.detection:
            self.empty_looks, self.vlm_plan = 0, []
            if is_found(look.detection, self.calibration):
                return None
            return self.approach(look)
        if move := self.turn_back():
            return move
        self.empty_looks += 1
        if (self.mode is Mode.HYBRID and not self.vlm_plan
                and self.empty_looks % VLM_EVERY_EMPTY_LOOKS == 0):
            decision = self.ask_vlm(look)
            self.vlm_plan = list(decision.moves) if decision else []
        if self.vlm_plan:
            return self.vlm_plan.pop(0)
        return self.map.move_to_unseen()

    def approach(self, look: Look) -> str:
        """Straight to the block if the way is free, else around what is on the map."""
        detection = look.detection
        self.aim = angle = viewing_angle(detection.offset)
        distance = floor_distance(detection.bottom * look.frame.shape[0], look.frame,
                                  self.calibration)
        self.target_at = self.map.point(angle, distance)
        near = detection.bottom > self.calibration.found_bottom - NEAR_MARGIN
        # What the camera sees now is more reliable than the map, which drifts.
        box_between = any(box < distance - SIGHT_MARGIN_CM for box_angle, box in look.boxes.items()
                          if abs(box_angle - angle) <= SIGHT_LINE_DEG)
        if near or not box_between:
            if not detection.centered:
                return "turn_right" if detection.offset > 0 else "turn_left"
            if not look.blocked:
                return "forward"
            if look.sensors.distance_cm is None and not box_between:
                return "approach"
        return self.map.move_to_point(angle, distance)

    def turn_back(self) -> str | None:
        """The block was in view but is not any more: face the place where it was."""
        if self.target_at is None:
            return None
        angle = self.map.angle_to_point(self.target_at)
        if abs(angle) < CAMERA_HFOV_DEG / 3:
            self.target_at = None       # It should be in view now, and it is not.
            return None
        self.aim = angle
        return "turn_left" if angle > 0 else "turn_right"

    def choose_with_vlm_only(self, look: Look) -> str | None:
        decision = self.ask_vlm(look)
        if decision is None:
            return self.map.move_to_unseen()
        if decision.target == "near" and decision.target_direction == "center":
            return None
        return decision.moves[0]

    def make_safe(self, move: str, look: Look) -> str:
        """Replace a move that needs room the dog does not have. A turn is always
        possible: without room in front, turn() starts backward."""
        if self.is_stuck(look):
            self.log.event("Vastgelopen: achteruit en opzij")
            self.vlm_plan = []
            self.escape = [f"turn_{self.map.free_side()}", "forward"]
            return "backward"
        if self.escape:
            move = self.escape.pop(0)
        if look.blocked and move == "forward":
            self.vlm_plan = []
            return f"turn_{self.map.free_side()}"
        return move

    def is_stuck(self, look: Look) -> bool:
        """Walked forward but nothing changed: a flank hangs behind a box. The narrow
        beam of the ultrasonic sensor cannot see that."""
        before = self.last_look
        if (self.last_move not in ("forward", "approach") or before is None or look.blocked
                or before.blocked or self.last_moved_s < MIN_PART_S):     # Refused, not stuck.
            return False
        if abs(look.sensors.distance_cm - before.sensors.distance_cm) > STUCK_DISTANCE_CM:
            return False
        if look.detection and before.detection:
            return abs(look.detection.bottom - before.detection.bottom) < STUCK_BOTTOM
        return look.detection is None and before.detection is None

    # --- VLM -----------------------------------------------------------------

    def ask_vlm(self, look: Look) -> VlmDecision | None:
        self.command(RobotAction(action="signal_thinking"))
        call = self.navigator.decide(look.frame, self.situation(look))
        self.log.vlm(call)
        return call.decision

    def situation(self, look: Look) -> str:
        distance = look.sensors.distance_cm
        measured = "unknown" if distance is None else f"{distance:.0f} cm"
        return (f"Distance straight ahead: {measured}. "
                f"Path straight ahead: {'BLOCKED by an obstacle' if look.blocked else 'free'}. "
                f"Map: {self.map.describe()}. Previous move: {self.last_move or 'none'}.")

    # --- Dog -----------------------------------------------------------------

    def step(self, move: str, look: Look) -> None:
        self.last_move = move
        detection = look.detection if self.mode is not Mode.VLM else None
        near = (detection is not None
                and detection.bottom > self.calibration.found_bottom - NEAR_MARGIN)
        if move in TURNS:
            self.turn(move, self.turn_angle(move), start_backward=look.blocked)
        elif move == "backward":
            self.walk(move, self.calibration.walk_seconds(BACKWARD_STEP_CM))
        else:
            careful = near or move == "approach"
            step = FORWARD_STEP_CM / 2 if careful else FORWARD_STEP_CM
            room = step if move == "approach" else look.sensors.distance_cm - CLEARANCE_CM
            self.walk(move, self.calibration.walk_seconds(min(step, max(room, MIN_STEP_CM))))

    def turn_angle(self, move: str) -> float:
        """Towards the block: exactly that far. Any other turn, such as a detour: a full step."""
        if self.aim is None or (self.aim > 0) != (move == "turn_left"):
            return TURN_STEP_DEG
        return min(max(abs(self.aim), MIN_TURN_DEG), MAX_AIM_DEG)

    def turn(self, move: str, angle: float, start_backward: bool) -> None:
        """The dog can only turn while walking. Alternating arcs forward and backward
        keeps it near the same spot. Never two arcs backward in a row: nothing guards
        the back, so it only walks back where it just came from, after a first arc."""
        side = move.removeprefix("turn_")
        backward = start_backward
        remaining = angle
        for part in range(MAX_TURN_PARTS):
            # Time to spare: the gyro ends the arc, this is only the limit.
            status = self.walk(f"back_{side}" if backward else move,
                               self.calibration.turn_seconds(remaining * 1.5), remaining)
            if status.status == "unknown":
                return
            if status.turned_deg is None:
                remaining -= self.calibration.turn_deg_per_s * status.moved_s
            else:
                remaining -= abs(status.turned_deg)
            no_room_in_front = not backward and status.moved_s < MIN_PART_S
            if remaining < TURN_TOLERANCE_DEG or (no_room_in_front and part > 0):
                return
            backward = not backward

    def walk(self, action: str, seconds: float, turn_deg: float | None = None) -> RobotStatus:
        command = RobotAction(action=action, duration_s=seconds, turn_deg=turn_deg)
        status = self.command(command)
        self.log.move(command, status)
        if status.status == "unknown":
            # Never resend a movement. By now it has ended by itself, so drop the
            # plan and look again instead of assuming anything.
            time.sleep(MAX_DURATION_S)
            self.vlm_plan = []
            return status
        self.last_moved_s = status.moved_s
        self.map.moved(action, status.moved_s, status.turned_deg)
        if status.outcome == "obstacle":
            self.vlm_plan = []
        return status

    def sense(self) -> SensorReading:
        """Measuring has no side effects, so unlike a movement it may be retried."""
        for _ in range(SENSE_ATTEMPTS):
            status = self.command(RobotAction(action="sense"))
            if status.status == "acknowledged":
                return status.sensors
        raise HuntAborted(f"Geen contact met de hond: {status.detail}")

    def command(self, action: RobotAction) -> RobotStatus:
        status = self.send(action)
        if status.outcome == "stopped":
            raise EmergencyStopped("Noodstop")
        if status.status in ("failed", "rejected"):
            raise HuntAborted(f"{action.action} geweigerd: {status.detail}")
        return status

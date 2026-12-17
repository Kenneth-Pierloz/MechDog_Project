"""The hunt itself: stop, look, (think), step.

OpenCV and the map steer whenever they know what to do, the VLM is asked when there is
no blue for a while. Safety never depends on the VLM: every move passes make_safe(),
and the dog has its own reflex on top (esp32/main.py).
"""
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from calibration import Calibration
from config import (BACKWARD_STEP_CM, CLEARANCE_CM, FORWARD_STEP_CM, MAX_SECONDS, MAX_STEPS,
                    SETTLE_SECONDS, TURN_STEP_DEG, VLM_EVERY_EMPTY_LOOKS)
from models import MAX_DURATION_S, RobotAction, RobotStatus, SensorReading, VlmDecision
from report import RunLog
from search_map import SearchMap
from vision import (Camera, Detection, annotate, box_profile, find_target, floor_distance, is_found,
                    viewing_angle)
from vlm import VlmNavigator

SENSE_ATTEMPTS = 3
NEAR_MARGIN = 0.2           # This close to found_bottom the block could slip under the camera.
MIN_STEP_CM = 5.0
STUCK_DISTANCE_CM = 3.0
STUCK_BOTTOM = 0.02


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
        self.last_move: str | None = None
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
        boxes = box_profile(frame, self.calibration)
        self.map.looked(boxes, sensors.distance_cm)
        self.log.look(annotate(frame, detection, boxes), detection, sensors)
        return Look(frame, detection, sensors)

    # --- Decisions -----------------------------------------------------------

    def choose(self, look: Look) -> str | None:
        """The wanted move, or None when the block has been found."""
        if self.mode is Mode.VLM:
            return self.choose_with_vlm_only(look)
        if look.detection:
            self.empty_looks, self.vlm_plan = 0, []
            if is_found(look.detection, self.calibration):
                return None
            return self.approach(look)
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
        if not look.blocked and detection.bottom > self.calibration.found_bottom - NEAR_MARGIN:
            if detection.centered:
                return "forward"
            return "turn_right" if detection.offset > 0 else "turn_left"
        distance = floor_distance(detection.bottom * look.frame.shape[0], look.frame)
        return self.map.move_to_point(viewing_angle(detection.offset), distance)

    def choose_with_vlm_only(self, look: Look) -> str | None:
        if self.vlm_plan:       # A turn that had to wait for a step backward.
            return self.vlm_plan.pop(0)
        decision = self.ask_vlm(look)
        if decision is None:
            return self.map.move_to_unseen()
        if decision.target == "near" and decision.target_direction == "center":
            return None
        return decision.moves[0]

    def make_safe(self, move: str, look: Look) -> str:
        """Replace a move that needs room the dog does not have. Turns need room as
        well, because a turn is an arc forward."""
        if self.is_stuck(look):
            self.log.event("Vastgelopen: achteruit en opzij")
            self.vlm_plan = []
            self.escape = [f"turn_{self.map.free_side()}", "forward"]
            return "backward"
        if look.blocked and self.last_move != "backward":
            # The map plans again by itself after this step. The VLM has no memory: without
            # its turn it would see a free path and walk back to the same obstacle.
            keep_turn = self.mode is Mode.VLM and move != "forward"
            self.vlm_plan = [move] if keep_turn else []
            return "backward"
        if self.escape:
            move = self.escape.pop(0)
        if look.blocked and move == "forward":
            # Already stepped back and still no room: only turning away helps.
            self.vlm_plan = []
            return f"turn_{self.map.free_side()}"
        return move

    def is_stuck(self, look: Look) -> bool:
        """Walked forward but nothing changed: a flank hangs behind a box. The narrow
        beam of the ultrasonic sensor cannot see that."""
        before = self.last_look
        if self.last_move != "forward" or before is None or look.blocked or before.blocked:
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
        action = RobotAction(action=move, duration_s=self.duration(move, look))
        status = self.command(action)
        self.log.move(action, status)
        self.last_move = move
        if status.status == "unknown":
            # Never resend a movement. By now it has ended by itself, so drop the
            # plan and look again instead of assuming anything.
            time.sleep(MAX_DURATION_S)
            self.vlm_plan = []
            return
        self.map.moved(move, status.moved_s)
        if status.outcome == "obstacle":
            self.vlm_plan = []

    def duration(self, move: str, look: Look) -> float:
        detection = look.detection if self.mode is not Mode.VLM else None
        near = (detection is not None
                and detection.bottom > self.calibration.found_bottom - NEAR_MARGIN)
        if move == "backward":
            return self.calibration.walk_seconds(BACKWARD_STEP_CM)
        if move == "forward":
            step = FORWARD_STEP_CM / 2 if near else FORWARD_STEP_CM
            room = (look.sensors.distance_cm or 0) - CLEARANCE_CM
            return self.calibration.walk_seconds(min(step, max(room, MIN_STEP_CM)))
        if near:
            return self.calibration.turn_seconds(viewing_angle(detection.offset))
        return self.calibration.turn_seconds(TURN_STEP_DEG)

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

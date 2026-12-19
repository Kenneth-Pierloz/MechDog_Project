"""The hunt itself: stop, look, (think), step.

OpenCV and the map steer whenever they know what to do, the VLM is asked when there is
no blue for a while. Safety never depends on the VLM: every move passes make_safe(),
and the dog has its own reflex on top (esp32/main.py).
"""
import math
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
from vision import (Camera, Detection, annotate, box_profile, find_target, floor_clear, floor_colour,
                    floor_distance, is_found, viewing_angle)
from vlm import VlmNavigator

SENSE_ATTEMPTS = 3
NEAR_MARGIN = 0.2           # This close to found_bottom the block could slip under the camera.
MIN_STEP_CM = 5.0
STUCK_DISTANCE_CM = 3.0
MAX_TURN_PARTS = 6
STEP_MARGIN_CM = 25         # A step stops this far from an echo: the dog walks on a bit.
TURN_ROOM_CM = 40           # A forward arc swings the head sideways: room it needs.
DETOUR_CLEAR_CM = 80        # Echo this far: the obstacle is passed.
OBSTACLE_AHEAD_CM = 100     # An echo this close at the start: the obstacle.
BEHIND_BOX_CM = 40          # The block lies about this far behind the front of the box.
BEHIND_REACHED_CM = 35
BEHIND_MAX_LOOKS = 25
SIDE_ROOM_CM = 30           # The same beside the beam: see room_to_turn().
TURN_SIDE_DEG = 35          # Boxes this far to the turning side count for that room.
BACK_ROOM_CM = 35           # Room behind for a backward arc, by the map.
TOO_CLOSE_CM = 5.0          # Automatic emergency stop: an echo this close in front.
PASS_HALF_WIDTH_CM = 10.0   # Towards the block: half the body (5 cm) + 5 cm to a box beside.
PASS_MEMORY_LOOKS = 20      # Towards the block, box points this old still count; see approach().
DOG_HALF_WIDTH_CM = 8       # Half the body (10 cm wide, sonar and camera in the middle) + 3 cm.
SILENT_BOX_CM = 45          # Without an echo: no box this close anywhere in view.
SHORT_ARC_S = 0.8           # Without room on either side: small arcs only.
TURN_TOLERANCE_DEG = 4
MIN_TURN_DEG = 6
MAX_AIM_DEG = 60
FLOOR_SURE_CM = 40         # The bottom of the picture is floor up to about 30 cm.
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


class TooClose(HuntAborted):
    """The automatic emergency stop: the sonar measured an obstacle too close."""


class EmergencyStopped(HuntAborted):
    """Someone pressed the emergency stop."""


@dataclass(frozen=True)
class Look:
    frame: np.ndarray
    detection: Detection | None
    sensors: SensorReading
    boxes: dict[float, float] = field(default_factory=dict)    # See box_profile().
    floor_free: bool = False    # No echo, but the camera sees only floor up close.

    @property
    def silent(self) -> bool:
        return self.sensors.distance_cm is None

    @property
    def blocked(self) -> bool:
        """No echo counts as blocked, unless the camera sees free floor: in an open
        room the sonar often hears nothing at all."""
        distance = self.sensors.distance_cm
        if distance is None:
            return not self.floor_free
        return distance <= CLEARANCE_CM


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
        self.last_backward = False        # Nothing guards the back: never twice in a row.
        self.tilt_warned = False
        self.behind_box: tuple[float, float] | None = None   # See choose().
        self.behind_looks = 0
        self.detour = None                # Side to pass an obstacle on; see make_safe().
        self.floor = None                 # Colour of the floor; see floor_clear().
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
            self.check_front(look)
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
        if sensors.upright is False and not self.tilt_warned:
            # On 18-12 the IMU said "not upright" in 4 of 5 readings while the dog stood
            # still, so it cannot end a hunt: it is logged, and a person watches.
            self.log.event("Let op: de IMU meldt dat de hond niet rechtop staat")
            self.tilt_warned = True
        frame = self.camera.fresh_frame(SETTLE_SECONDS)
        ahead = sensors.distance_cm
        if self.last_move is None and ahead is not None and ahead < OBSTACLE_AHEAD_CM:
            # The assignment: the block lies behind the obstacle in front of the start.
            self.behind_box = self.map.point(0.0, ahead + BEHIND_BOX_CM)
        if self.floor is None and (sensors.distance_cm or 0) > FLOOR_SURE_CM:
            self.floor = floor_colour(frame)    # A valid echo far away: floor in front.
        detection = find_target(frame, self.calibration)
        for _ in range(EXTRA_LOOKS if self.target_at else 0):
            if detection:
                break
            frame = self.camera.fresh_frame(SETTLE_SECONDS)
            detection = find_target(frame, self.calibration)
        boxes = box_profile(frame, self.calibration, self.floor)
        self.map.looked(boxes, sensors.distance_cm)
        self.log.look(annotate(frame, detection, boxes), detection, sensors)
        floor_free = sensors.distance_cm is None and self.sees_free_floor(frame, boxes)
        return Look(frame, detection, sensors, boxes, floor_free)

    def check_front(self, look: Look) -> None:
        """The automatic emergency stop. Only the sonar measures, and only in front:
        beside and behind it the dog has no sensor (see approach() for the sides).
        The block itself may come this close: it is no obstacle."""
        distance = look.sensors.distance_cm
        if look.detection is None and distance is not None and distance <= TOO_CLOSE_CM:
            raise TooClose(f"Noodstop: te dicht bij obstakel ({distance:.0f} cm voor de hond)")

    def sees_free_floor(self, frame: np.ndarray, boxes: dict[float, float]) -> bool:
        """Only floor up close, like at the start, and no box near anywhere in view."""
        return (self.floor is not None and floor_clear(frame, self.calibration, self.floor)
                and min(boxes.values(), default=math.inf) >= SILENT_BOX_CM)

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
        if self.behind_box is not None and self.mode is not Mode.VLM:
            # First straight round the obstacle to the place behind it, where the block
            # should lie: wandering by the map and the VLM took minutes on the real dog.
            self.behind_looks += 1
            near = math.dist(self.behind_box, (self.map.x, self.map.y)) < BEHIND_REACHED_CM
            if near or self.behind_looks > BEHIND_MAX_LOOKS:
                self.behind_box = None        # There and not found: search the rest.
                self.behind_looks = -1        # Only once.
            else:
                return self.map.move_to_xy(self.behind_box)
        # In the start zone the way forward is known: around the obstacle. The VLM's
        # tours there cost time; past it, the VLM helps to look around.
        if (self.mode is Mode.HYBRID and not self.vlm_plan and not self.map.in_start_zone()
                and self.empty_looks % VLM_EVERY_EMPTY_LOOKS == 0):
            decision = self.ask_vlm(look)
            # Only the first move: longer plans of the VLM led the real dog astray, and
            # after one move it looks again anyway (8/20 found with whole plans in the
            # simulation, 16/20 without VLM).
            self.vlm_plan = list(decision.moves[:1]) if decision else []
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
        # Beside the way to the block, a box is out of view: the camera sees only 15
        # degrees to each side. The real dog brushed past one, so here older box points
        # count too, with 5 cm room beside the body.
        beside = self.map.free_ahead(PASS_HALF_WIDTH_CM, max_age=PASS_MEMORY_LOOKS)
        if detection.centered and beside < distance - SIGHT_MARGIN_CM:
            self.log.event(f"Doos naast de weg naar het blokje ({beside:.0f} cm): eromheen")
            return self.map.move_to_point(angle, distance)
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
        searching = look.detection is None and self.target_at is None
        distance = look.sensors.distance_cm
        if self.detour and (look.floor_free or (distance or 0) >= DETOUR_CLEAR_CM):
            self.detour = None                   # A clear view: the obstacle is passed.
        if self.detour and searching:
            # Keep turning to one side until the way is clear. Choosing a side anew
            # each look made the dog sway left and right in front of the same box.
            move = f"turn_{self.detour}"
            self.vlm_plan = []
        if (move in ("turn_left", "turn_right") and searching
                and not self.map.keeps_forward(move, self.turn_angle(move))):
            move = "turn_right" if move == "turn_left" else "turn_left"   # Not back.
            if self.detour:
                self.detour = move.removeprefix("turn_")   # Then pass on the other side.
        # Searching, the dog stays far enough from a box to turn forward in front of it;
        # only the block itself is worth coming closer for.
        needed = TURN_ROOM_CM + MIN_STEP_CM if searching else STEP_MARGIN_CM + MIN_STEP_CM
        if move == "forward" and (look.blocked or self.free_ahead(look) < needed):
            self.vlm_plan = []
            self.empty_looks = 1     # Advice that ran into a wall: let the map lead a while.
            self.detour = self.detour or self.map.free_side()
            return f"turn_{self.detour}"
        if (move == "forward" and searching
                and not self.map.stays_inside(FORWARD_STEP_CM)):
            self.vlm_plan = []
            self.detour = self.detour or self.map.side_to_centre()
            self.log.event("Rand van de arena: terug naar binnen")
            return f"turn_{self.detour}"
        if move == "forward" and look.silent:
            # Only the camera vouches for the floor: a short step, which the dog's
            # reflex lets go on without an echo (a real echo still stops it).
            return "approach"
        return move

    def is_stuck(self, look: Look) -> bool:
        """Walked forward but nothing changed: a flank hangs behind a box. The narrow
        beam of the ultrasonic sensor cannot see that."""
        before = self.last_look
        if (self.last_move not in ("forward", "approach") or before is None or look.blocked
                or before.blocked or self.last_moved_s < MIN_PART_S       # Refused, not stuck.
                or look.silent or before.silent):     # Free floor, but no echo to compare.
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
        measured = ("no echo (open space or a slanted surface)" if distance is None
                    else f"{distance:.0f} cm")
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
            self.turn(move, self.turn_angle(move), look)
        elif move == "backward":
            self.walk(move, self.calibration.walk_seconds(BACKWARD_STEP_CM))
        else:
            careful = near or move == "approach"
            step = FORWARD_STEP_CM / 2 if careful else FORWARD_STEP_CM
            room = step if move == "approach" else self.free_ahead(look) - STEP_MARGIN_CM
            self.walk(move, self.calibration.walk_seconds(min(step, max(room, MIN_STEP_CM))))

    def turn_angle(self, move: str) -> float:
        """Towards the block: exactly that far. Any other turn, such as a detour: a full step."""
        if self.aim is None or (self.aim > 0) != (move == "turn_left"):
            return TURN_STEP_DEG
        return min(max(abs(self.aim), MIN_TURN_DEG), MAX_AIM_DEG)

    def free_ahead(self, look: Look) -> float:
        """Room straight ahead for the whole body: the sonar in the middle, the map
        (this look and earlier ones) beside it."""
        sonar = look.sensors.distance_cm if look.sensors.distance_cm is not None else math.inf
        return min(sonar, self.map.free_ahead(DOG_HALF_WIDTH_CM))

    def room_to_turn(self, side: str, look: Look) -> tuple[bool, bool]:
        """(room in front, room behind) for an arc to this side.

        In front: a forward arc swings the head sideways, out of the sonar beam, so it
        needs more room than a step, also beside the beam towards the turning side.
        Without an echo the camera may vouch for the floor. Behind there is no sensor:
        only the map, with boxes seen earlier, and never twice backward in a row
        without that the map has seen the room."""
        distance = look.sensors.distance_cm
        if distance is None:
            front = look.floor_free
        else:
            front = distance >= TURN_ROOM_CM
        # Beside the beam only camera estimates and older echoes: they come out short
        # (about 9 cm at the start) and drift, so they get a smaller limit.
        front = front and self.map.free_ahead(DOG_HALF_WIDTH_CM, side) >= SIDE_ROOM_CM
        sign = 1 if side == "left" else -1
        front = front and not any(0 <= angle * sign <= TURN_SIDE_DEG and box < SIDE_ROOM_CM
                                  for angle, box in look.boxes.items())
        back = self.map.behind_clear(BACK_ROOM_CM)
        return front, back

    def turn(self, move: str, angle: float, look: Look) -> None:
        """The dog can only turn while walking. Alternating arcs forward and backward
        keeps it near the same spot. Each arc goes only where there is room; with room
        nowhere, the arcs are small (see room_to_turn)."""
        side = move.removeprefix("turn_")
        front, back = self.room_to_turn(side, look)
        backward = not front and (back or not self.last_backward)
        cramped = not front and not back
        camera_clear = front and look.sensors.distance_cm is None
        remaining = angle
        for part in range(MAX_TURN_PARTS):
            # Time to spare: the gyro ends the arc, this is only the limit.
            seconds = self.calibration.turn_seconds(remaining * 1.5)
            if cramped or (backward and not back):
                seconds = min(seconds, SHORT_ARC_S)
            status = self.walk(f"back_{side}" if backward else move, seconds, remaining,
                               camera_clear=camera_clear and part == 0 and not backward)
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

    def walk(self, action: str, seconds: float, turn_deg: float | None = None,
             camera_clear: bool = False) -> RobotStatus:
        command = RobotAction(action=action, duration_s=seconds, turn_deg=turn_deg,
                              camera_clear=camera_clear)
        status = self.command(command)
        self.log.move(command, status)
        if status.status == "unknown":
            # Never resend a movement. By now it has ended by itself, so drop the
            # plan and look again instead of assuming anything.
            time.sleep(MAX_DURATION_S)
            self.vlm_plan = []
            return status
        self.last_moved_s = status.moved_s
        if status.moved_s >= MIN_PART_S:
            self.last_backward = action.startswith("back")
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

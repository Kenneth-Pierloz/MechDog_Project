"""Data contracts between hunt, broker, bridge and VLM."""
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

MIN_DURATION_S = 0.1
MAX_DURATION_S = 2.0  # Must match MAX_DURATION in esp32/main.py.

# There is deliberately no "stop" action: stopping has its own queue, so it never
# waits behind a command that is still running.
Action = Literal["forward", "approach", "backward", "turn_left", "turn_right",
                 "back_left", "back_right", "sense", "reset", "signal_thinking", "signal_found"]
TURNS = frozenset({"turn_left", "turn_right", "back_left", "back_right"})
# approach = forward, but a silent sonar does not stop it (see esp32/main.py).
MOVES = TURNS | {"forward", "approach", "backward"}


def new_command_id() -> str:
    return str(uuid4())


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# --- Laptop -> dog -----------------------------------------------------------

class RobotAction(BaseModel):
    action: Action
    duration_s: float | None = Field(default=None, ge=MIN_DURATION_S, le=MAX_DURATION_S)
    # A turn ends at this angle (measured by the gyro) or after duration_s.
    turn_deg: float | None = Field(default=None, ge=1, le=180)
    # The camera saw free floor in front: a silent sonar may not stop this forward turn.
    camera_clear: bool = False

    @property
    def is_move(self) -> bool:
        return self.action in MOVES

    @model_validator(mode="after")
    def validate_duration(self):
        if self.is_move and self.duration_s is None:
            raise ValueError("Movement requires a duration")
        if not self.is_move and self.duration_s is not None:
            raise ValueError(f"{self.action} must not have a duration")
        if self.turn_deg is not None and self.action not in TURNS:
            raise ValueError(f"{self.action} must not have an angle")
        if self.camera_clear and self.action not in ("turn_left", "turn_right"):
            raise ValueError("Only a forward turn can rely on the camera")
        return self


class RobotCommand(RobotAction):
    command_id: str = Field(default_factory=new_command_id)
    robot_id: str
    created_at: datetime = Field(default_factory=utc_now)


# --- Dog -> laptop -----------------------------------------------------------

class SensorReading(BaseModel):
    # None means "no valid measurement", never "nothing there".
    distance_cm: float | None = None
    # None means the IMU could not be read.
    upright: bool | None = None


class DogReply(BaseModel):
    """UDP reply of the ESP32 (see esp32/main.py)."""
    id: str
    ok: bool
    # done: finished; obstacle: reflex cut the move short; stopped: emergency stop.
    result: Literal["done", "obstacle", "stopped", "error"]
    detail: str = ""
    moved_s: float = Field(default=0.0, ge=0)
    # Measured by the gyro; left is positive. None: not measured.
    turned_deg: float | None = None
    distance_cm: float | None = None
    upright: bool | None = None


class RobotStatus(BaseModel):
    command_id: str
    robot_id: str
    status: Literal["acknowledged", "unknown", "failed", "rejected"]
    outcome: Literal["done", "obstacle", "stopped"] | None = None
    detail: str = ""
    moved_s: float = 0.0
    turned_deg: float | None = None
    sensors: SensorReading = Field(default_factory=SensorReading)
    created_at: datetime = Field(default_factory=utc_now)


# --- VLM ---------------------------------------------------------------------

VlmMove = Literal["forward", "turn_left", "turn_right"]


class VlmDecision(BaseModel):
    """The only thing a VLM can say. It picks direction and order, never a
    distance or duration: the code adds those from the calibration."""
    model_config = ConfigDict(extra="forbid")

    observation: str
    target: Literal["not_visible", "far", "near"]
    target_direction: Literal["none", "left", "center", "right"]
    moves: list[VlmMove] = Field(min_length=1, max_length=5)

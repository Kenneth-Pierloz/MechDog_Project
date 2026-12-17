"""Classical computer vision: the camera stream, the blue block and coloured boxes."""
import math
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from calibration import Calibration
from config import CAMERA_HEIGHT_CM, CAMERA_HFOV_DEG, CAMERA_URL

MIN_BLOB_AREA_PX = 40
CENTER_TOLERANCE = 0.25      # |offset| below this counts as straight ahead.
BOX_MIN_PIXELS = 10          # Per image column.
PROFILE_RAYS = 31


@dataclass(frozen=True)
class Detection:
    x: int
    y: int
    w: int
    h: int
    offset: float       # -1 = left image edge, 0 = centre, 1 = right image edge
    bottom: float       # Lower edge of the blob: 0 = top of image, 1 = bottom

    @property
    def centered(self) -> bool:
        return abs(self.offset) <= CENTER_TOLERANCE


def blue_mask(frame: np.ndarray, calibration: Calibration) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(calibration.hsv_lower), np.array(calibration.hsv_upper))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def find_target(frame: np.ndarray, calibration: Calibration) -> Detection | None:
    """The largest blue blob, or None."""
    contours, _ = cv2.findContours(blue_mask(frame, calibration),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_BLOB_AREA_PX:
        return None
    x, y, w, h = cv2.boundingRect(largest)
    height, width = frame.shape[:2]
    return Detection(x, y, w, h, offset=(x + w / 2) / (width / 2) - 1,
                     bottom=(y + h) / height)


def is_found(detection: Detection, calibration: Calibration) -> bool:
    """Close to the block: the lower a blob on the floor appears, the nearer it is.

    Not judged with the ultrasonic sensor: its beam is wide, so it may report the
    edge of a box while the block behind it is still far away.
    """
    return detection.centered and detection.bottom >= calibration.found_bottom


def floor_distance(row: float, frame: np.ndarray) -> float:
    """Distance to a point on the floor, from its image row. Assumes a level camera,
    so it is rough: good enough for the map, not for safety."""
    height, width = frame.shape[:2]
    below_horizon = row - height / 2
    if below_horizon <= 1:
        return math.inf
    return CAMERA_HEIGHT_CM * focal_length(width) / below_horizon


def focal_length(width: int) -> float:
    return width / 2 / math.tan(math.radians(CAMERA_HFOV_DEG / 2))


def viewing_angle(offset: float) -> float:
    """Horizontal offset (-1..1) to degrees; left is positive."""
    return -math.degrees(math.atan(offset * math.tan(math.radians(CAMERA_HFOV_DEG / 2))))


def box_profile(frame: np.ndarray, calibration: Calibration) -> dict[float, float]:
    """Per viewing angle the distance to a brightly coloured box, or infinity."""
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    saturation = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)[:, :, 1]
    boxes = (saturation >= calibration.box_min_saturation) & (blue_mask(frame, calibration) == 0)
    width = frame.shape[1]
    profile = {}
    for column in np.linspace(0, width - 1, PROFILE_RAYS).astype(int):
        angle = viewing_angle((column + 0.5) / (width / 2) - 1)
        rows = np.flatnonzero(boxes[:, column])
        profile[angle] = math.inf
        if len(rows) >= BOX_MIN_PIXELS:
            # The lowest pixel is where the box touches the floor.
            profile[angle] = floor_distance(rows[-1], frame) / math.cos(math.radians(angle))
    return profile


def annotate(frame: np.ndarray, detection: Detection | None,
             boxes: dict[float, float] | None = None) -> np.ndarray:
    """Yellow: the blue block with offset / lower edge. Green ticks: directions with a box."""
    view = frame.copy()
    for angle, distance in (boxes or {}).items():
        if math.isfinite(distance):
            column = int(frame.shape[1] / 2 - focal_length(frame.shape[1])
                         * math.tan(math.radians(angle)))
            cv2.line(view, (column, 0), (column, 8), (0, 255, 0), 2)
    if detection:
        d = detection
        cv2.rectangle(view, (d.x, d.y), (d.x + d.w, d.y + d.h), (0, 255, 255), 2)
        cv2.putText(view, f"{d.offset:+.2f} / {d.bottom:.2f}", (d.x, max(d.y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return view


class Camera:
    """Keeps only the newest frame.

    Reading in a thread matters: OpenCV buffers the stream, so reading only when
    needed would return images from before the dog stopped.
    """

    def __init__(self, url: str = CAMERA_URL, timeout_s: float = 15.0):
        self._source = int(url) if url.isdigit() else url
        self._timeout_s = timeout_s
        self._condition = threading.Condition()
        self._frame: np.ndarray | None = None
        self._received_at = 0.0
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._read_forever, daemon=True)

    def __enter__(self) -> "Camera":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._closed.set()
        self._thread.join(timeout=3)

    def fresh_frame(self, settle_s: float = 0.0) -> np.ndarray:
        """A frame received at least settle_s from now, so never a moving one."""
        not_before = time.monotonic() + settle_s
        with self._condition:
            arrived = self._condition.wait_for(lambda: self._received_at > not_before,
                                               timeout=settle_s + self._timeout_s)
            if not arrived:
                raise ConnectionError(f"No camera image from {self._source}")
            return self._frame.copy()

    def _read_forever(self) -> None:
        while not self._closed.is_set():
            capture = cv2.VideoCapture(self._source)
            while not self._closed.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                with self._condition:
                    self._frame, self._received_at = frame, time.monotonic()
                    self._condition.notify_all()
            capture.release()
            self._closed.wait(1)  # Stream dropped: reconnect.

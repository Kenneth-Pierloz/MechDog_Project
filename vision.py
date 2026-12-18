"""Classical computer vision: the camera stream, the blue block and coloured boxes."""
import http.client
import math
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import cv2
import numpy as np

from calibration import Calibration
from config import CAMERA_HEIGHT_CM, CAMERA_HFOV_DEG, CAMERA_QUEUE, CAMERA_URL

MIN_BLOB_AREA_PX = 12
# A blob only counts if it is as wide as a block or ball would be at that distance. That
# rejects blue clothes and bags, and noise far away. The ball in real pictures measured 2.5 to 3.1 cm.
SMALL_BLOB_AREA_PX = 150
TARGET_WIDTH_CM = (1.4, 7.0)
MIN_FILL = 0.55
MIN_ASPECT, MAX_ASPECT = 0.3, 2.5     # Height / width.
CORE_MIN_SATURATION = 145
CORE_MIN_VALUE = 120
SNAPSHOT_TIMEOUT_SECONDS = 3
MAX_FLOOR_CM = 400           # Wide, because 1 degree of body sway is already 1 m at this distance.
CENTER_TOLERANCE = 0.5       # |offset| below this counts as straight ahead: about 8 degrees.
BOX_MIN_VALUE = 80
FLOOR_ROWS = 20
FLOOR_HUE_MARGIN = 8
FLOOR_SATURATION_MARGIN = 50
CLEAR_FLOOR_CM = 50
CLEAR_SATURATION_MARGIN = 60
PALE = 100               # Below this saturation a colour counts as grey: the boxes are vivid.
CLEAR_VALUE_MARGIN = 90       # Sunlight and shade on the same floor.
CLEAR_FLOOR_SHARE = 0.9
CLEAR_LINE_PX = 7              # Tile joints are thin lines: no obstacle.
MAX_TARGET_SHARE = 0.25        # A blob this big is a tinted picture, not the block.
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
    """Every pixel that may belong to the target. Wide on purpose: in poor light the
    ball is pale or dark. find_target() then judges each blob as a whole."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(calibration.hsv_lower), np.array(calibration.hsv_upper))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def find_target(frame: np.ndarray, calibration: Calibration) -> Detection | None:
    """The largest blue blob that stands on the arena floor, or None."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
    _, labels, blobs, _ = cv2.connectedComponentsWithStats(blue_mask(frame, calibration))
    candidates = [blob for label, blob in enumerate(blobs.tolist())
                  if label > 0 and is_target_like(*blob, frame, calibration)   # 0: background
                  and has_target_colour(hsv[labels == label])]
    if not candidates:
        return None
    x, y, w, h, _ = max(candidates, key=lambda blob: blob[4])
    height, width = frame.shape[:2]
    return Detection(x, y, w, h, offset=(x + w / 2) / (width / 2) - 1,
                     bottom=(y + h) / height)


def has_target_colour(pixels: np.ndarray) -> bool:
    """The target has a vivid core, also when it is pale or dark overall. Measured on all
    real pictures: balls 153 and higher, clothes, bags and shadows 134 and lower, or dark."""
    saturation, value = np.percentile(pixels[:, 1:], 90, axis=0)
    return saturation >= CORE_MIN_SATURATION and value >= CORE_MIN_VALUE


def is_target_like(x: int, y: int, w: int, h: int, area: int, frame: np.ndarray,
                   calibration: Calibration) -> bool:
    distance = floor_distance(y + h, frame, calibration)
    if area < MIN_BLOB_AREA_PX or distance > MAX_FLOOR_CM:
        return False
    if area > MAX_TARGET_SHARE * frame.shape[0] * frame.shape[1]:
        return False        # The whole picture blue: the camera's colour went off.
    if y + h >= frame.shape[0] - 1:
        return True         # Runs out of the picture, so right in front of the dog.
    if not MIN_FILL <= area / (w * h) or not MIN_ASPECT <= h / w <= MAX_ASPECT:
        return False        # A ball or block is compact; a sleeve or strap is not.
    width_cm = math.hypot(distance, CAMERA_HEIGHT_CM) * w / focal_length(frame.shape[1])
    # A large one may look too narrow: partly behind a box.
    return width_cm <= TARGET_WIDTH_CM[1] and (
        area >= SMALL_BLOB_AREA_PX or width_cm >= TARGET_WIDTH_CM[0])


def is_found(detection: Detection, calibration: Calibration) -> bool:
    """Close to the block: the lower a blob on the floor appears, the nearer it is.

    Not judged with the ultrasonic sensor: its beam is wide, so it may report the
    edge of a box while the block behind it is still far away.
    """
    return detection.centered and detection.bottom >= calibration.found_bottom


def angle_below_axis(row: float, frame: np.ndarray) -> float:
    height, width = frame.shape[:2]
    return math.degrees(math.atan((row - height / 2) / focal_length(width)))


def floor_distance(row: float, frame: np.ndarray, calibration: Calibration) -> float:
    """Distance to a point on the floor, from its image row. Rough, because the body
    sways: good enough for the map, not for safety."""
    angle = calibration.camera_tilt_deg + angle_below_axis(row, frame)
    if angle <= 0.2:
        return math.inf     # At or above the horizon.
    return CAMERA_HEIGHT_CM / math.tan(math.radians(angle))


def tilt_for(bottom: float, distance_cm: float, frame: np.ndarray) -> float:
    """The camera tilt that puts a floor point at this distance on this image row."""
    down = math.degrees(math.atan(CAMERA_HEIGHT_CM / distance_cm))
    return round(down - angle_below_axis(bottom * frame.shape[0], frame), 1)


def focal_length(width: int) -> float:
    return width / 2 / math.tan(math.radians(CAMERA_HFOV_DEG / 2))


def viewing_angle(offset: float) -> float:
    """Horizontal offset (-1..1) to degrees; left is positive."""
    return -math.degrees(math.atan(offset * math.tan(math.radians(CAMERA_HFOV_DEG / 2))))


def floor_colour(frame: np.ndarray) -> np.ndarray:
    """Median HSV of the bottom of the picture: the floor, if nothing stands right in front."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV).astype(int)
    floor = hsv[-FLOOR_ROWS:, frame.shape[1] // 4: 3 * frame.shape[1] // 4]
    return np.median(floor.reshape(-1, 3), axis=0)


def like_colour(hsv: np.ndarray, reference: np.ndarray) -> np.ndarray:
    hue_difference = np.abs(hsv[..., 0] - reference[0])
    hue_difference = np.minimum(hue_difference, 180 - hue_difference)
    # Pale colours: the hue is mostly noise; a grey floor looks bluish in the shade.
    alike = (hue_difference < FLOOR_HUE_MARGIN) | (hsv[..., 1] < PALE) & (reference[1] < PALE)
    alike &= np.abs(hsv[..., 1] - reference[1]) < CLEAR_SATURATION_MARGIN
    return alike & (np.abs(hsv[..., 2] - reference[2]) < CLEAR_VALUE_MARGIN)


def floor_clear(frame: np.ndarray, calibration: Calibration, floor: np.ndarray,
                distance_cm: float = CLEAR_FLOOR_CM) -> bool:
    """True if the camera sees nothing but floor up to this distance, over its whole width.
    For when the sonar gets no echo. Anything that differs from the floor counts as an
    obstacle, coloured or not. floor: floor_colour() of a picture known to show floor,
    because a box right in front fills the bottom of the picture as well."""
    if not like_colour(floor_colour(frame), floor):
        return False
    height = frame.shape[0]
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV).astype(int)
    top = next((row for row in range(height) if floor_distance(row, frame, calibration)
                <= distance_cm), height)
    near = hsv[top:]
    if near.size == 0:
        return False
    unlike = (~like_colour(near, floor)).astype(np.uint8)
    kernel = np.ones((CLEAR_LINE_PX, CLEAR_LINE_PX), np.uint8)
    unlike = cv2.morphologyEx(unlike, cv2.MORPH_OPEN, kernel)
    return 1 - float(unlike.mean()) >= CLEAR_FLOOR_SHARE


def box_profile(frame: np.ndarray, calibration: Calibration,
                floor: np.ndarray | None = None) -> dict[float, float]:
    """Per viewing angle the distance to a brightly coloured box, or infinity.

    Coloured light makes the floor itself look coloured, so a box must differ from the
    floor: another hue, or much more saturated. floor: floor_colour() of a picture known
    to show floor. Without it the bottom of this picture counts as floor, which fails
    when a box stands right in front of the dog.
    """
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    hue, saturation, value = cv2.split(cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV))
    floor_hue, floor_saturation = (floor if floor is not None else floor_colour(frame))[:2]
    hue_difference = np.abs(hue.astype(int) - int(floor_hue))
    hue_difference = np.minimum(hue_difference, 180 - hue_difference)
    unlike_floor = ((hue_difference >= FLOOR_HUE_MARGIN)
                    | (saturation >= floor_saturation + FLOOR_SATURATION_MARGIN))
    # In the dark the saturation is only noise.
    boxes = ((saturation >= calibration.box_min_saturation) & (value >= BOX_MIN_VALUE)
             & unlike_floor & (blue_mask(frame, calibration) == 0))
    width = frame.shape[1]
    profile = {}
    for column in np.linspace(0, width - 1, PROFILE_RAYS).astype(int):
        angle = viewing_angle((column + 0.5) / (width / 2) - 1)
        rows = np.flatnonzero(boxes[:, column])
        profile[angle] = math.inf
        if len(rows) >= BOX_MIN_PIXELS:
            # The lowest pixel is where the box touches the floor.
            profile[angle] = floor_distance(rows[-1], frame, calibration) / math.cos(math.radians(angle))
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


class Snapshots:
    """Single pictures from /capture, with the same methods as cv2.VideoCapture.

    Measured over a phone hotspot: the video stream stalled up to 16 s and then blocked
    new viewers, while 109 of 109 single pictures arrived, the slowest in 2.7 s.
    """

    def __init__(self, url: str):
        address = urlparse(url)
        self._path = address.path
        self._connection = http.client.HTTPConnection(address.hostname, address.port or 80,
                                                      timeout=SNAPSHOT_TIMEOUT_SECONDS)

    def read(self) -> tuple[bool, np.ndarray | None]:
        try:
            self._connection.request("GET", self._path)
            data = self._connection.getresponse().read()
        except (OSError, http.client.HTTPException):
            return False, None
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        return frame is not None, frame

    def release(self) -> None:
        self._connection.close()


class Camera:
    """Keeps only the newest frame.

    Reading in a thread matters: OpenCV buffers the stream, so reading only when
    needed would return images from before the dog stopped. The camera itself also
    keeps a queue; fresh_frame() skips it.
    """

    def __init__(self, url: str = CAMERA_URL, timeout_s: float = 30.0):
        self._source = int(url) if url.isdigit() else url
        self._timeout_s = timeout_s
        self._condition = threading.Condition()
        self._frame: np.ndarray | None = None
        self._count = 0
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._read_forever, daemon=True)

    def __enter__(self) -> "Camera":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._closed.set()
        self._thread.join(timeout=3)

    def fresh_frame(self, settle_s: float = 0.0) -> np.ndarray:
        """A frame taken at least settle_s from now, so never a moving one."""
        time.sleep(settle_s)
        return self.next_frame(skip=CAMERA_QUEUE)

    def next_frame(self, skip: int = 0) -> np.ndarray:
        """The next frame to arrive, after skipping some. It may be slightly old."""
        with self._condition:
            wanted = self._count + skip + 1
            arrived = self._condition.wait_for(lambda: self._count >= wanted,
                                               timeout=self._timeout_s)
            if not arrived:
                raise ConnectionError(f"No camera image from {self._source}")
            return self._frame.copy()

    def _read_forever(self) -> None:
        while not self._closed.is_set():
            snapshots = str(self._source).endswith("/capture")
            capture = Snapshots(self._source) if snapshots else cv2.VideoCapture(self._source)
            while not self._closed.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                with self._condition:
                    self._frame = frame
                    self._count += 1
                    self._condition.notify_all()
            capture.release()
            self._closed.wait(1)  # Stream dropped: reconnect.

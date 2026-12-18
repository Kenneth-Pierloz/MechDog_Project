"""On-site calibration: the look of the blue block, and gait speed on this floor.

python calibration.py hsv     sliders on the live camera image; f = block is at 30 cm
python calibration.py gait    the dog walks and turns; you measure
"""
import argparse

from pydantic import BaseModel, Field

from config import CALIBRATION_FILE
from models import MAX_DURATION_S, MIN_DURATION_S, TURNS, RobotAction


class Calibration(BaseModel):
    # OpenCV HSV: hue 0-179, saturation and value 0-255.
    hsv_lower: tuple[int, int, int] = (100, 110, 50)
    hsv_upper: tuple[int, int, int] = (130, 255, 255)
    # Boxes are more saturated than the floor and the walls.
    box_min_saturation: int = Field(default=130, ge=0, le=255)
    # Lower edge of the block in the image (0 = top, 1 = bottom) at 30 cm.
    found_bottom: float = Field(default=0.87, gt=0, le=1)
    # How far the camera looks down. Follows from the same block at 30 cm.
    camera_tilt_deg: float = Field(default=8.7, gt=-30, lt=70)
    # Guesses until you run "calibration.py gait" on the real floor.
    walk_cm_per_s: float = Field(default=10.0, gt=0)
    turn_deg_per_s: float = Field(default=12.0, gt=0)

    @classmethod
    def load(cls) -> "Calibration":
        if CALIBRATION_FILE.exists():
            return cls.model_validate_json(CALIBRATION_FILE.read_text(encoding="utf-8"))
        return cls()

    def save(self) -> None:
        CALIBRATION_FILE.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        print("Opgeslagen in", CALIBRATION_FILE.name)

    def walk_seconds(self, distance_cm: float) -> float:
        return clamp_duration(distance_cm / self.walk_cm_per_s)

    def turn_seconds(self, angle_deg: float) -> float:
        return clamp_duration(abs(angle_deg) / self.turn_deg_per_s)


def clamp_duration(seconds: float) -> float:
    return round(min(max(seconds, MIN_DURATION_S), MAX_DURATION_S), 2)


def ignore(_value: int) -> None:
    """OpenCV trackbars require a callback."""


def calibrate_hsv() -> None:
    import cv2
    from vision import Camera, annotate, blue_mask, box_profile, find_target, tilt_for

    calibration = Calibration.load()
    window = "f = blokje ligt op 30 cm, s = opslaan, q = stoppen"
    cv2.namedWindow(window)
    names = ("H", "S", "V")
    for bound, values in (("min", calibration.hsv_lower), ("max", calibration.hsv_upper)):
        for name, value in zip(names, values):
            cv2.createTrackbar(f"{name} {bound}", window, value, 179 if name == "H" else 255, ignore)
    cv2.createTrackbar("dozen S", window, calibration.box_min_saturation, 255, ignore)
    with Camera() as camera:
        while True:
            calibration.box_min_saturation = cv2.getTrackbarPos("dozen S", window)
            calibration.hsv_lower = tuple(cv2.getTrackbarPos(f"{n} min", window) for n in names)
            calibration.hsv_upper = tuple(cv2.getTrackbarPos(f"{n} max", window) for n in names)
            frame = camera.next_frame()
            detection = find_target(frame, calibration)
            mask = cv2.cvtColor(blue_mask(frame, calibration), cv2.COLOR_GRAY2BGR)
            view = annotate(frame, detection, box_profile(frame, calibration))
            cv2.imshow(window, cv2.hconcat([view, mask]))
            key = cv2.waitKey(30) & 0xFF
            if key == ord("s"):
                calibration.save()
            elif key == ord("f") and detection:
                # A margin, because the dog never stops at exactly 30 cm.
                calibration.found_bottom = round(detection.bottom * 0.97, 2)
                calibration.camera_tilt_deg = tilt_for(detection.bottom, 30, frame)
                print(f"Gevonden vanaf onderrand {calibration.found_bottom}, "
                      f"camera kijkt {calibration.camera_tilt_deg} graden omlaag")
            elif key == ord("q"):
                break
    cv2.destroyAllWindows()


def measure(action: str, question: str) -> float:
    """Run one action three times and return the average speed per second."""
    from messaging import send_action

    total = walked = 0.0
    for attempt in range(1, 4):
        input(f"[{attempt}/3] Zet de hond klaar, {MAX_DURATION_S:.0f} s '{action}'. Enter = start ")
        status = send_action(RobotAction(action=action, duration_s=MAX_DURATION_S))
        if status.outcome != "done":
            raise SystemExit(f"Meting afgebroken: {status.status} {status.outcome} {status.detail}")
        if action in TURNS and status.turned_deg is not None:
            print(f"De hond mat zelf {status.turned_deg:.0f} graden")
            total += abs(status.turned_deg)
        else:
            total += float(input(question).replace(",", "."))
        walked += status.moved_s
    return total / walked


def calibrate_gait() -> None:
    from messaging import send_action

    calibration = Calibration.load()
    status = send_action(RobotAction(action="reset"))
    if status.status != "acknowledged":
        raise SystemExit(f"Hond niet bereikbaar: {status.detail}")
    calibration.walk_cm_per_s = measure("forward", "Afgelegde afstand in cm: ")
    calibration.turn_deg_per_s = measure("turn_left", "Gedraaide hoek in graden: ")
    calibration.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["hsv", "gait"])
    if parser.parse_args().what == "hsv":
        calibrate_hsv()
    else:
        calibrate_gait()


if __name__ == "__main__":
    main()

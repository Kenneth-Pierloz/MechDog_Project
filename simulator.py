"""A simulated 2 x 2 m arena: movement, ultrasonic sensor and camera image.

It exists to test the logic with repeatable situations. Speeds and noise are
guesses, so success rates measured here say nothing about the real dog.
"""
import math
import random
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from config import CAMERA_HFOV_DEG, MOCK_SPEED

ARENA_CM = 200.0
DOG_RADIUS_CM = 10.0
CAMERA_HEIGHT_CM = 12.0
WALL_HEIGHT_CM = 25.0
SAFE_DISTANCE_CM = 15.0     # Same reflex as in esp32/main.py.
SONAR_HALF_ANGLE_DEG = 10
SONAR_MAX_CM = 400.0
WIDTH, HEIGHT = 320, 240
FOCAL_PX = (WIDTH / 2) / math.tan(math.radians(CAMERA_HFOV_DEG / 2))
TICK_S = 0.05

# cm/s and degrees/s. A turn is a forward arc, as on the real dog.
GAIT = {"forward": (10.0, 0.0), "backward": (-10.0, 0.0),
        "turn_left": (8.0, 30.0), "turn_right": (8.0, -30.0)}

SCENARIOS = ("open", "obstacle", "multi")


@dataclass(frozen=True)
class Box:
    """Axis-aligned box on the floor; x and y are its centre, color is BGR."""
    x: float
    y: float
    width: float
    depth: float
    height: float
    color: tuple[int, int, int]


def blue_block(x: float, y: float) -> Box:
    return Box(x, y, 5, 5, 5, (200, 70, 20))


class SimulatedDog:
    def __init__(self, scenario: str = "obstacle", seed: int = 0, speed: float = MOCK_SPEED):
        self.speed = speed
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.reset_arena(scenario, seed)

    def reset_arena(self, scenario: str, seed: int) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")
        rng = random.Random(seed)
        with self._lock:
            self._rng = rng
            self.x, self.y = 100 + rng.uniform(-10, 10), 25.0
            self.heading = 90 + rng.uniform(-10, 10)
            self.collisions = 0
            self.obstacles: list[Box] = []
            if scenario == "open":
                self.target = blue_block(100 + rng.uniform(-30, 30), rng.uniform(110, 150))
                return
            box = Box(100 + rng.uniform(-10, 10), 90, 40, 25, 30, (40, 40, 220))
            self.obstacles.append(box)
            self.target = blue_block(box.x + rng.uniform(-8, 8), rng.uniform(130, 160))
            if scenario == "multi":
                self.obstacles.append(Box(25, rng.uniform(100, 160), 30, 30, 30, (30, 200, 240)))
                self.obstacles.append(Box(175, rng.uniform(60, 140), 30, 30, 30, (60, 190, 60)))

    # --- Movement ------------------------------------------------------------

    def move(self, action: str, duration_s: float) -> tuple[str, float]:
        """Walk in (accelerated) real time. Returns outcome and simulated seconds."""
        speed, turn = GAIT[action]
        with self._lock:
            speed *= self._rng.gauss(1, 0.08)
            turn = turn * self._rng.gauss(1, 0.08) + self._rng.gauss(0, 2)
        elapsed = 0.0
        while elapsed < duration_s:
            if self._stop.is_set():
                return "stopped", elapsed
            if speed > 0 and self.distance() < SAFE_DISTANCE_CM:
                return "obstacle", elapsed
            with self._lock:
                self.heading += turn * TICK_S
                x = self.x + speed * TICK_S * math.cos(math.radians(self.heading))
                y = self.y + speed * TICK_S * math.sin(math.radians(self.heading))
                if self._is_free(x, y):
                    self.x, self.y = x, y
                else:
                    self.collisions += 1
            elapsed += TICK_S
            time.sleep(TICK_S / self.speed)
        return "done", elapsed

    def stop(self) -> None:
        """Latched, like the real dog: no movement until release()."""
        self._stop.set()

    def release(self) -> None:
        self._stop.clear()

    def _is_free(self, x: float, y: float) -> bool:
        if not all(DOG_RADIUS_CM <= value <= ARENA_CM - DOG_RADIUS_CM for value in (x, y)):
            return False
        return all(math.hypot(max(abs(x - box.x) - box.width / 2, 0),
                              max(abs(y - box.y) - box.depth / 2, 0)) >= DOG_RADIUS_CM
                   for box in self.obstacles)

    # --- Sensors -------------------------------------------------------------

    def distance(self) -> float:
        """Nearest wall or box in the beam. The low block stays under the beam:
        the worst case, so the hunt may not rely on the sonar to find it."""
        with self._lock:
            offsets = np.arange(-SONAR_HALF_ANGLE_DEG, SONAR_HALF_ANGLE_DEG + 1.0, 2.0)
            origin, directions = self._rays(offsets)
            hits = [wall_hit(origin, directions)]
            hits += [box_hit(origin, directions, box) for box in self.obstacles]
            return float(min(np.min(hits) + self._rng.gauss(0, 0.5), SONAR_MAX_CM))

    def render(self) -> np.ndarray:
        with self._lock:
            columns = np.arange(WIDTH) + 0.5 - WIDTH / 2
            angles = -np.degrees(np.arctan(columns / FOCAL_PX))
            origin, directions = self._rays(angles)
            to_depth = np.cos(np.radians(angles))
            surfaces = [(wall_hit(origin, directions) * to_depth, WALL_HEIGHT_CM, (205, 210, 215))]
            surfaces += [(box_hit(origin, directions, box) * to_depth, box.height, box.color)
                         for box in [*self.obstacles, self.target]]
        image = np.full((HEIGHT, WIDTH, 3), 235, np.uint8)
        image[HEIGHT // 2:] = (120, 130, 135)
        for column in range(WIDTH):
            # Painter's algorithm: far surfaces first.
            for depth, height, color in sorted(
                    ((depths[column], h, c) for depths, h, c in surfaces), reverse=True):
                if np.isfinite(depth):
                    scale = FOCAL_PX / max(depth, 1.0)
                    top = int(HEIGHT / 2 + (CAMERA_HEIGHT_CM - height) * scale)
                    bottom = int(HEIGHT / 2 + CAMERA_HEIGHT_CM * scale)
                    image[max(top, 0):min(bottom, HEIGHT), column] = color
        noise = np.random.default_rng().normal(0, 5, image.shape)
        return cv2.GaussianBlur(np.clip(image + noise, 0, 255).astype(np.uint8), (3, 3), 0)

    def truth(self) -> dict:
        """What really happened: near the block and facing it?"""
        with self._lock:
            dx, dy = self.target.x - self.x, self.target.y - self.y
            distance = math.hypot(dx, dy) - DOG_RADIUS_CM
            angle = (math.degrees(math.atan2(dy, dx)) - self.heading + 180) % 360 - 180
            return {"found": distance <= 45 and abs(angle) <= 25,
                    "distance_cm": round(distance, 1), "angle_deg": round(angle, 1),
                    "collisions": self.collisions}

    def _rays(self, offsets_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Camera and sonar sit at the front of the dog."""
        heading = math.radians(self.heading)
        origin = np.array([self.x + DOG_RADIUS_CM * math.cos(heading),
                           self.y + DOG_RADIUS_CM * math.sin(heading)])
        angles = np.radians(self.heading + offsets_deg)
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        directions[np.abs(directions) < 1e-9] = 1e-9
        return origin, directions


def wall_hit(origin: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Distance along each ray to the arena wall."""
    exits = np.maximum((0 - origin) / directions, (ARENA_CM - origin) / directions)
    return np.maximum(exits.min(axis=1), 0)


def box_hit(origin: np.ndarray, directions: np.ndarray, box: Box) -> np.ndarray:
    """Distance along each ray to a box (slab method), infinite on a miss."""
    half = np.array([box.width, box.depth]) / 2
    center = np.array([box.x, box.y])
    first = (center - half - origin) / directions
    second = (center + half - origin) / directions
    entry = np.minimum(first, second).max(axis=1)
    leave = np.maximum(first, second).min(axis=1)
    return np.where((entry <= leave) & (leave > 0), np.maximum(entry, 0), np.inf)

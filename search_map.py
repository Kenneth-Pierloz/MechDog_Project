"""Map of where the dog has looked, and the route to what it has not seen yet.

The dog has no odometry, so its pose is dead reckoning (gait time x calibrated speed)
from a fixed start: middle of one side, nose inwards. The pose drifts, so the map
only chooses directions. It is never used to judge safety or to report "found".
"""
import heapq
import math

import cv2
import numpy as np

from calibration import Calibration
from config import ARENA_CM, START_FROM_EDGE_CM
from models import TURNS

CELL_CM = 10
VIEW_RANGE_CM = 170.0        # Furthest at which the real ball was recognised.
SONAR_HALF_ANGLE_DEG = 12
WALL_MARGIN_CM = 15.0        # An echo this close to the edge is the arena wall.
CLOSE_COST = 6.0             # Extra cost of a cell right next to an obstacle or the edge.
TURN_COST_PER_DEG = 0.06
LOOK_AHEAD_CELLS = 3
STRAIGHT_DEG = 20.0

UNKNOWN, SEEN, OBSTACLE = 0, 1, 2
NEIGHBOURS = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0)]
DIRECTIONS = {"left": 60.0, "ahead": 0.0, "right": -60.0}

Cell = tuple[int, int]       # (row, column) = (y, x) in steps of CELL_CM


class SearchMap:
    def __init__(self, calibration: Calibration):
        self.calibration = calibration
        self.x, self.y = ARENA_CM / 2, START_FROM_EDGE_CM
        self.heading = 90.0  # Degrees, counter-clockwise; 90 = away from the start edge.
        self.size = round(ARENA_CM / CELL_CM)
        self.grid = np.full((self.size, self.size), UNKNOWN, np.uint8)
        self.path = [(self.x, self.y)]

    # --- Updating ------------------------------------------------------------

    def moved(self, action: str, seconds: float, turned_deg: float | None = None) -> None:
        """turned_deg is the angle measured by the gyro; without it, time x speed."""
        if turned_deg is None:
            turned_deg = 0.0
            if action in TURNS:
                turned_deg = self.calibration.turn_deg_per_s * seconds
                if action.endswith("right"):
                    turned_deg = -turned_deg
        self.heading += turned_deg
        # Turns are arcs, so they change the position as well.
        distance = self.calibration.walk_cm_per_s * seconds
        x, y = self.point(0.0, -distance if action.startswith("back") else distance)
        self.x = min(max(x, 0.0), ARENA_CM)
        self.y = min(max(y, 0.0), ARENA_CM)
        self.path.append((self.x, self.y))

    def looked(self, boxes: dict[float, float], distance_cm: float | None) -> None:
        """Process one look.

        boxes: viewing angle (degrees, left positive) -> distance to a coloured box in
        that direction, infinite if there is none. The ultrasonic distance is more
        accurate and replaces the camera estimate inside its beam.
        """
        ranges = dict(boxes)
        if distance_cm is not None:
            beam = [angle for angle in boxes if abs(angle) <= SONAR_HALF_ANGLE_DEG]
            hit = [angle for angle in beam if math.isfinite(boxes[angle])]
            for angle in hit or sorted(beam, key=abs)[:1]:
                ranges[angle] = distance_cm
        for angle, distance in ranges.items():
            self._trace(angle, distance)

    def _trace(self, angle: float, distance_cm: float) -> None:
        """Newest evidence wins: cells along the ray are free, the end is an obstacle."""
        for step in np.arange(0.0, min(distance_cm, VIEW_RANGE_CM), CELL_CM / 2):
            self._mark(self._cell(*self.point(angle, step)), SEEN)
        if distance_cm < VIEW_RANGE_CM:
            x, y = self.point(angle, distance_cm + CELL_CM / 2)
            if all(WALL_MARGIN_CM < value < ARENA_CM - WALL_MARGIN_CM for value in (x, y)):
                self._mark(self._cell(x, y), OBSTACLE)

    def _mark(self, cell: Cell, value: int) -> None:
        if self._inside(cell):
            self.grid[cell] = value

    # --- Choosing a direction ------------------------------------------------

    def move_to_unseen(self) -> str:
        """First move towards the best combination of much unseen area and little effort."""
        unseen = (self.grid == UNKNOWN).astype(np.float32)
        if unseen.sum() < 0.05 * unseen.size:
            # Everything seen without result: drift or a missed block. Start over.
            self.grid[self.grid == SEEN] = UNKNOWN
            unseen = (self.grid == UNKNOWN).astype(np.float32)
        gain = cv2.boxFilter(unseen, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
        costs, previous = self._travel_costs()
        score = np.where(unseen > 0, gain / (costs + 3.0), 0.0)
        goal = np.unravel_index(int(np.argmax(score)), score.shape)
        return self._first_move((int(goal[0]), int(goal[1])), previous)

    def move_to_point(self, angle: float, distance_cm: float) -> str:
        """First move towards a point seen from here, around known obstacles."""
        row, column = self._cell(*self.point(angle, distance_cm))
        goal = (min(max(row, 0), self.size - 1), min(max(column, 0), self.size - 1))
        _, previous = self._travel_costs(goal)
        return self._first_move(goal, previous)

    def free_side(self) -> str:
        """The side away from the nearest known obstacle."""
        cells = [(int(row), int(column)) for row, column in np.argwhere(self.grid == OBSTACLE)]
        if not cells:
            return "left" if self.unseen_share("left") >= self.unseen_share("right") else "right"
        dog_row, dog_column = self._dog_cell()
        nearest = min(cells, key=lambda cell: math.dist(cell, (dog_row, dog_column)))
        return "right" if self._angle_to(nearest) > 0 else "left"

    def unseen_share(self, direction: str) -> float:
        """Share of the arena in a direction that has not been looked at yet."""
        cells = set()
        for offset in range(-30, 31, 5):
            for step in range(CELL_CM, int(VIEW_RANGE_CM), CELL_CM):
                cell = self._cell(*self.point(DIRECTIONS[direction] + offset, step))
                if self._inside(cell):
                    cells.add(cell)
        return float(np.mean([self.grid[cell] == UNKNOWN for cell in cells])) if cells else 0.0

    def describe(self) -> str:
        return ", ".join(f"{name} {self.unseen_share(name):.0%} unexplored" for name in DIRECTIONS)

    def _travel_costs(self, goal: Cell | None = None) -> tuple[np.ndarray, dict[Cell, Cell]]:
        """Dijkstra from the dog; unknown cells count as passable."""
        blocked = self.grid == OBSTACLE
        if goal is not None:
            blocked[goal] = False
        near = cv2.dilate(blocked.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        near[[0, -1], :] = near[:, [0, -1]] = True
        start = self._dog_cell()
        costs = np.full(self.grid.shape, np.inf)
        costs[start] = 0.0
        previous: dict[Cell, Cell] = {}
        queue = [(0.0, start)]
        while queue:
            cost, cell = heapq.heappop(queue)
            if cost > costs[cell]:
                continue
            for row_step, column_step in NEIGHBOURS:
                neighbour = (cell[0] + row_step, cell[1] + column_step)
                if not self._inside(neighbour) or blocked[neighbour]:
                    continue
                step = math.hypot(row_step, column_step)
                new_cost = cost + step * (CLOSE_COST if near[neighbour] else 1.0)
                if cell == start:
                    new_cost += TURN_COST_PER_DEG * abs(self._angle_to(neighbour))
                if new_cost < costs[neighbour]:
                    costs[neighbour] = new_cost
                    previous[neighbour] = cell
                    heapq.heappush(queue, (new_cost, neighbour))
        return costs, previous

    def _first_move(self, goal: Cell, previous: dict[Cell, Cell]) -> str:
        route = [goal]
        while route[-1] in previous:
            route.append(previous[route[-1]])
        route.reverse()
        waypoint = route[min(LOOK_AHEAD_CELLS, len(route) - 1)]
        angle = self._angle_to(waypoint)
        if abs(angle) <= STRAIGHT_DEG:
            return "forward"
        return "turn_left" if angle > 0 else "turn_right"

    # --- Geometry ------------------------------------------------------------

    def point(self, angle: float, distance_cm: float) -> tuple[float, float]:
        direction = math.radians(self.heading + angle)
        return self.x + distance_cm * math.cos(direction), self.y + distance_cm * math.sin(direction)

    def _angle_to(self, cell: Cell) -> float:
        return self.angle_to_point(((cell[1] + 0.5) * CELL_CM, (cell[0] + 0.5) * CELL_CM))

    def angle_to_point(self, point: tuple[float, float]) -> float:
        """Degrees to turn to face a point of the arena; left is positive."""
        dx, dy = point[0] - self.x, point[1] - self.y
        return (math.degrees(math.atan2(dy, dx)) - self.heading + 180) % 360 - 180

    @staticmethod
    def _cell(x: float, y: float) -> Cell:
        return math.floor(y / CELL_CM), math.floor(x / CELL_CM)

    def _dog_cell(self) -> Cell:
        row, column = self._cell(self.x, self.y)
        return min(row, self.size - 1), min(column, self.size - 1)

    def _inside(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.size and 0 <= cell[1] < self.size

    # --- Report --------------------------------------------------------------

    def to_image(self, pixels_per_cell: int = 20) -> np.ndarray:
        """Dark = unseen, light = seen, red = obstacle, line = estimated path."""
        palette = np.array([[70, 70, 70], [225, 225, 225], [0, 0, 220]], np.uint8)
        image = cv2.resize(palette[self.grid], None, fx=pixels_per_cell, fy=pixels_per_cell,
                           interpolation=cv2.INTER_NEAREST)
        scale = pixels_per_cell / CELL_CM
        points = (np.array(self.path) * scale).astype(np.int32)
        cv2.polylines(image, [points], False, (200, 100, 0), 2)
        cv2.circle(image, points[0].tolist(), 5, (0, 160, 0), -1)
        cv2.circle(image, points[-1].tolist(), 5, (0, 140, 255), -1)
        return cv2.flip(image, 0)  # The start edge is at the bottom.

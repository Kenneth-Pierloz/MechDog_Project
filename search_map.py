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
SWING_CM = 6.0               # How far the head swings out in one forward arc.
RECENT_LOOKS = 6             # Older echoes drift away with the dead reckoning.
FORWARD_DEG = 90.0           # The start heading: into the arena, where the block lies.
MAX_FROM_FORWARD_DEG = 100.0 # Until past the start zone, never turn further back than this.
FENCE_SLACK_CM = 10.0        # The position drifts: allow this much past the edge.
START_ZONE_CM = 70.0         # From the start edge: seen from the start, the block is not here.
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
        # Every echo and box, also the ones taken for the arena wall: a big box can look
        # like a wall, and the back of the dog must avoid both. See behind_clear().
        self.hits: list[tuple[int, tuple[float, float]]] = []     # (look number, point)
        self.looks = 0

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
        self.looks += 1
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
            self.hits.append((self.looks, self.point(angle, distance_cm)))
            x, y = self.point(angle, distance_cm + CELL_CM / 2)
            if all(WALL_MARGIN_CM < value < ARENA_CM - WALL_MARGIN_CM for value in (x, y)):
                self._mark(self._cell(x, y), OBSTACLE)

    def _mark(self, cell: Cell, value: int) -> None:
        if self._inside(cell):
            self.grid[cell] = value

    # --- Choosing a direction ------------------------------------------------

    def move_to_unseen(self) -> str:
        """First move towards the best combination of much unseen area and little effort."""
        unseen = self._unseen_ahead()
        if unseen.sum() < 0.05 * unseen.size:
            # Everything seen without result: drift or a missed block. Start over.
            self.grid[self.grid == SEEN] = UNKNOWN
            unseen = self._unseen_ahead()
        gain = cv2.boxFilter(unseen, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
        costs, previous = self._travel_costs()
        score = np.where(unseen > 0, gain / (costs + 3.0), 0.0)
        goal = np.unravel_index(int(np.argmax(score)), score.shape)
        return self._first_move((int(goal[0]), int(goal[1])), previous)

    def move_to_xy(self, point: tuple[float, float]) -> str:
        """First move towards a point of the arena, around known obstacles."""
        row, column = self._cell(*point)
        goal = (min(max(row, 0), self.size - 1), min(max(column, 0), self.size - 1))
        _, previous = self._travel_costs(goal)
        return self._first_move(goal, previous)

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

    def behind_clear(self, room_cm: float) -> bool:
        """No known obstacle behind the dog within this distance. The back has no sensor:
        only boxes seen earlier warn it."""
        for angle in range(150, 211, 10):
            for distance in np.arange(CELL_CM / 2, room_cm + 0.1, CELL_CM / 2):
                cell = self._cell(*self.point(angle, distance))
                if self._inside(cell) and self.grid[cell] == OBSTACLE:
                    return False
        for _, (x, y) in self.hits:
            distance = math.dist((x, y), (self.x, self.y))
            behind = abs((self.angle_to_point((x, y)) + 180) % 360 - 180) >= 150
            if distance <= room_cm + CELL_CM / 2 and behind:
                return False
        return True

    def _unseen_ahead(self) -> np.ndarray:
        """Unseen cells, but not in the start zone: the block lies further into the arena,
        behind the obstacle, so the search goes forwards, past the obstacle."""
        unseen = (self.grid == UNKNOWN).astype(np.float32)
        unseen[:int(START_ZONE_CM // CELL_CM), :] = 0
        return unseen

    def off_forward(self, heading: float | None = None) -> float:
        """Degrees between a heading (default: the dog's) and the start heading."""
        heading = self.heading if heading is None else heading
        return abs((heading - FORWARD_DEG + 180) % 360 - 180)

    def stays_inside(self, distance_cm: float) -> bool:
        """Would a step of this length keep the dog in the arena? The room around it
        is not part of the search: the dog walked out to curtains and chairs."""
        x, y = self.point(0.0, distance_cm)
        return all(-FENCE_SLACK_CM <= value <= ARENA_CM + FENCE_SLACK_CM for value in (x, y))

    def side_to_centre(self) -> str:
        centre = (ARENA_CM / 2, ARENA_CM / 2)
        return "left" if self.angle_to_point(centre) > 0 else "right"

    def in_start_zone(self) -> bool:
        return self.y <= START_ZONE_CM

    def keeps_forward(self, move: str, degrees: float) -> bool:
        """False if this turn, in the start zone, takes the dog too far from forwards.
        Past it, the dog may look anywhere: it may have walked past the block."""
        if not self.in_start_zone():
            return True
        new = self.heading + (degrees if move.endswith("left") else -degrees)
        return (self.off_forward(new) <= MAX_FROM_FORWARD_DEG
                or self.off_forward(new) < self.off_forward())

    def free_ahead(self, half_width_cm: float, side: str | None = None,
                   max_age: int = RECENT_LOOKS) -> float:
        """Distance the dog can walk straight on, with its own width: the nearest echo or
        box point in the strip in front of it. The sonar only sees a narrow beam in the
        middle, and the camera only 15 degrees to each side, so a box corner beside the
        beam comes from earlier looks. side: widen the strip to that side only, for the
        head that swings out in a forward arc, by SWING_CM."""
        nearest = math.inf
        for seen, point in self.hits:
            if seen <= self.looks - max_age:
                continue
            distance = math.dist(point, (self.x, self.y))
            angle = math.radians(self.angle_to_point(point))
            ahead, lateral = distance * math.cos(angle), distance * math.sin(angle)
            low, high = -half_width_cm, half_width_cm
            if side == "left":
                high += SWING_CM
            elif side == "right":
                low -= SWING_CM
            if ahead > 0 and low <= lateral <= high:
                nearest = min(nearest, ahead)
        return nearest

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

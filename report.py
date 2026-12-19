"""Evidence of every attempt: frames, a JSONL log and a Dutch report."""
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from config import RUNS_DIR, VLM_MODEL
from models import RobotAction, RobotStatus, SensorReading
from vision import Detection
from vlm import VlmCall


@dataclass
class RunLog:
    folder: Path
    started: float = field(default_factory=time.monotonic)
    looks: int = 0
    moves: int = 0
    reflex_stops: int = 0
    vlm_calls: list[VlmCall] = field(default_factory=list)

    def __post_init__(self):
        self.folder.mkdir(parents=True, exist_ok=True)

    def look(self, frame: np.ndarray, detection: Detection | None, sensors: SensorReading) -> None:
        self.looks += 1
        self.save_frame(f"{self.looks:03d}", frame)
        seen = (f"blauw op {detection.offset:+.2f}, onderrand {detection.bottom:.2f}"
                if detection else "geen blauw")
        distance = "?" if sensors.distance_cm is None else f"{sensors.distance_cm:.0f}"
        self._write("look", f"{seen}, {distance} cm vrij", look=self.looks,
                    distance_cm=sensors.distance_cm, blue=detection is not None)

    def move(self, action: RobotAction, status: RobotStatus) -> None:
        self.moves += 1
        self.reflex_stops += status.outcome == "obstacle"
        self._write("move", f"{action.action} {action.duration_s} s -> "
                            f"{status.outcome or status.status}",
                    status=status.model_dump(mode="json"))

    def vlm(self, call: VlmCall) -> None:
        self.vlm_calls.append(call)
        decision = call.decision
        text = (f"{decision.observation[:200]} -> {', '.join(decision.moves)}"
                if decision else call.error)
        self._write("vlm", f"({call.seconds:.1f} s) {text}", seconds=round(call.seconds, 2),
                    tokens=[call.input_tokens, call.output_tokens],
                    decision=decision.model_dump() if decision else None)

    def event(self, text: str) -> None:
        self._write("event", text)

    def save_frame(self, name: str, frame: np.ndarray) -> None:
        cv2.imwrite(str(self.folder / f"{name}.jpg"), frame)

    def _write(self, kind: str, text: str, **data) -> None:
        elapsed = time.monotonic() - self.started
        print(f"  {elapsed:6.1f}s {kind:5} {text}")
        entry = {"t": round(elapsed, 2), "kind": kind, "text": text, **data}
        with (self.folder / "log.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")


@dataclass(frozen=True)
class Attempt:
    number: int
    claimed: bool           # The dog says it found the block.
    confirmed: bool         # Ground truth: a person, or the simulator.
    seconds: float
    log: RunLog
    note: str = ""

    @property
    def verdict(self) -> str:
        if self.confirmed:
            return "gevonden"
        return "vals alarm" if self.claimed else "niet gevonden"


def new_series_folder(mode: str) -> Path:
    return RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{mode}"


def write_report(folder: Path, mode: str, attempts: list[Attempt], environment: str) -> str:
    calls = [call for attempt in attempts for call in attempt.log.vlm_calls]
    successes = sum(attempt.confirmed for attempt in attempts)
    lines = [
        f"# Verslag Kleurenjacht ({mode})", "",
        f"- Datum: {datetime.now():%d-%m-%Y %H:%M}",
        f"- Omgeving: {environment}",
        f"- Model: {VLM_MODEL if calls else 'geen VLM gebruikt'}",
        f"- **Slaagpercentage: {successes}/{len(attempts)} = {successes / len(attempts):.0%}**",
        f"- Gemiddelde duur: {np.mean([a.seconds for a in attempts]):.0f} s per poging",
        f"- Pogingen met een botsing: {sum('botsing' in a.note for a in attempts)}",
        f"- Pogingen met een automatische noodstop (te dicht bij obstakel): "
        f"{sum('Noodstop' in a.note for a in attempts)}",
    ]
    if calls:
        valid = sum(call.decision is not None for call in calls)
        latencies = [call.seconds for call in calls]
        cost = sum(call.cost_usd for call in calls) / len(attempts)
        lines += [
            f"- VLM-calls: {len(calls)}, waarvan {valid} met een geldig antwoord",
            f"- VLM-latentie: mediaan {np.median(latencies):.1f} s, maximum {max(latencies):.1f} s",
            f"- Geschatte kost: ${cost:.4f} per poging",
        ]
    lines += ["", "| # | Resultaat | Duur (s) | Bewegingen | Reflexstops | VLM-calls | Opmerking |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {a.number} | {a.verdict} | {a.seconds:.0f} | {a.log.moves} | "
              f"{a.log.reflex_stops} | {len(a.log.vlm_calls)} | {a.note} |" for a in attempts]
    text = "\n".join(lines) + "\n"
    (folder / "verslag.md").write_text(text, encoding="utf-8")
    return text

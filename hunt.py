"""Kleurenjacht: let the dog search for the blue block and report.

python hunt.py --mock                       five attempts in the simulated arena
python hunt.py --runs 5                     five attempts with the real dog
python hunt.py --mock --mode vlm            VLM only, to compare with hybrid
"""
import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import cv2
from pika.exceptions import AMQPError

from calibration import Calibration
from config import MOCK_HTTP_PORT, MOCK_SPEED
from hunter import HuntAborted, Hunter, Mode, TooClose
from messaging import send_action, send_stop
from models import RobotAction
from report import Attempt, RunLog, new_series_folder, write_report
from simulator import SCENARIOS
from vision import Camera
from vlm import VlmNavigator


def mock_request(path: str, **query) -> dict:
    url = f"http://127.0.0.1:{MOCK_HTTP_PORT}/{path}?{urlencode(query)}"
    with urlopen(url, timeout=5) as response:
        return json.load(response)


def prepare(args: argparse.Namespace, number: int) -> None:
    """Set up the arena; with the real dog a person authorises every attempt."""
    if args.mock:
        mock_request("arena", scenario=args.scenario, seed=args.seed + number)
        return
    print("\nZet de hond en het blokje klaar. Houd stop.py open in een andere terminal.")
    if input("Arena vrij? Typ START: ").strip() != "START":
        raise SystemExit("Geannuleerd, er is niets verstuurd.")


def release_dog() -> None:
    """Lift the latch of an earlier emergency stop. Only at the start of a series:
    a stop pressed between two attempts must stay in force."""
    status = send_action(RobotAction(action="reset"))
    if status.status != "acknowledged":
        raise SystemExit(f"Hond niet bereikbaar: {status.detail}")


def stop_dog() -> None:
    try:
        send_stop()
    except (AMQPError, OSError):
        print("!!! Broker onbereikbaar: zet de hond met de hand uit !!!")


def ask(question: str) -> bool:
    return input(f"{question} (j/n) ").strip().lower() == "j"


def confirm(args: argparse.Namespace, claimed: bool) -> tuple[bool, str]:
    """The dog's own claim does not count for the success rate. A touched box is
    reported: the dog must always stop in time."""
    if args.mock:
        truth = mock_request("truth")
        note = f"blokje op {truth['distance_cm']} cm, {truth['collisions']} botsingen"
        return claimed and truth["found"], note
    found = claimed and ask("Staat de hond echt bij het blokje?")
    return found, "botsing" if ask("Raakte de hond een obstakel, ook maar licht?") else ""


def run_attempt(args: argparse.Namespace, number: int, camera: Camera,
                navigator: VlmNavigator | None, folder: Path) -> tuple[Attempt, bool]:
    """Run one attempt. The second value tells whether the series may go on."""
    print(f"\n=== Poging {number}/{args.runs} ({args.mode}) ===")
    log = RunLog(folder / f"poging-{number}")
    hunter = Hunter(camera, send_action, navigator, args.mode, log, Calibration.load())
    claimed, problem, interrupted, go_on = False, "", False, True
    try:
        claimed = hunter.run()
    except (HuntAborted, AMQPError, OSError) as error:
        problem = str(error) or type(error).__name__
        stop_dog()
        go_on = isinstance(error, TooClose)     # The dog works: the series goes on.
    except KeyboardInterrupt:
        # Ctrl+C or a person ending a bad attempt: it counts, as a failure.
        stop_dog()
        interrupted = True
        print("\nPoging onderbroken, stop verstuurd. Ze telt als niet gevonden.")
    seconds = time.monotonic() - log.started
    cv2.imwrite(str(log.folder / "kaart.png"), hunter.map.to_image())
    confirmed, note = confirm(args, claimed)
    attempt = Attempt(number, claimed, confirmed, seconds, log, "; ".join(
        part for part in (problem, "onderbroken" if interrupted else "", note) if part))
    print(f"--> {attempt.verdict} na {seconds:.0f} s ({attempt.note})")
    return attempt, go_on


def run_series(args: argparse.Namespace, folder: Path, attempts: list[Attempt]) -> None:
    navigator = None if args.mode is Mode.CV else VlmNavigator()
    if navigator:
        print("VLM laden en testen...")
        navigator.warm_up()
    with Camera() as camera:
        camera.fresh_frame()  # Fail before the dog moves if there is no image.
        for number in range(1, args.runs + 1):
            prepare(args, number)
            if number == 1:
                release_dog()
            attempt, may_continue = run_attempt(args, number, camera, navigator, folder)
            attempts.append(attempt)
            if not may_continue:
                return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", type=Mode, choices=list(Mode), default=Mode.HYBRID)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--mock", action="store_true", help="simulated arena (mock_robot.py)")
    parser.add_argument("--scenario", choices=SCENARIOS, default="obstacle", help="with --mock")
    parser.add_argument("--seed", type=int, default=0, help="with --mock: choose other arenas")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    folder = new_series_folder(args.mode)
    attempts: list[Attempt] = []
    try:
        run_series(args, folder, attempts)
    except KeyboardInterrupt:
        stop_dog()
        print("\nOnderbroken, stop verstuurd.")
    except (AMQPError, OSError) as error:
        print(f"Gestopt: {error or type(error).__name__}\n"
              "Draaien LavinMQ, de bridge (of mock_robot.py), de camera en het VLM?")
    except Exception:
        stop_dog()          # A bug must never leave the dog walking.
        print("\nFout in het programma: stop verstuurd.")
        raise
    if attempts:
        environment = (f"simulatie '{args.scenario}', hond {MOCK_SPEED:g}x versneld"
                       if args.mock else "echte hond")
        print("\n" + write_report(folder, args.mode, attempts, environment))
        print("Beelden, log en kaart:", folder)


if __name__ == "__main__":
    main()

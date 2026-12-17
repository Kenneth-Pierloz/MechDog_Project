"""Emergency stop. Keep this open in its own terminal during every run.

python stop.py          every Enter sends a stop
python stop.py --now    send one stop and exit
"""
import sys

from messaging import send_stop


def main() -> None:
    if "--now" in sys.argv[1:]:
        send_stop()
        print("STOP sent")
        return
    print("NOODSTOP: druk op Enter om de hond te stoppen (Ctrl+C om af te sluiten).")
    try:
        while True:
            input()
            send_stop()
            print("STOP verstuurd")
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()

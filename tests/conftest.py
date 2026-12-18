"""Make the project importable and shield the tests from a local .env and calibration."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.update({"ROBOT_IP": "127.0.0.1", "ROBOT_ID": "test", "VLM_MODEL": "test-model",
                   "SETTLE_SECONDS": "0", "CAMERA_HFOV_DEG": "30", "CAMERA_HEIGHT_CM": "9.5",
                   "UDP_TIMEOUT_SECONDS": "3"})

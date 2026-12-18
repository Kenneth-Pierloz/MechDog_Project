"""Central configuration: every environment-dependent value lives here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Broker and robot
AMQP_URL = os.getenv("AMQP_URL", "amqp://guest:guest@127.0.0.1:5672/%2F")
ROBOT_ID = os.getenv("ROBOT_ID", "01")
ROBOT_IP = os.getenv("ROBOT_IP", "127.0.0.1")
ROBOT_UDP_PORT = int(os.getenv("ROBOT_UDP_PORT", "5005"))
COMMAND_QUEUE = f"mechdog.{ROBOT_ID}.commands"
STATUS_QUEUE = f"mechdog.{ROBOT_ID}.status"
STOP_QUEUE = f"mechdog.{ROBOT_ID}.stop"
UDP_TIMEOUT_SECONDS = float(os.getenv("UDP_TIMEOUT_SECONDS", "5"))
STATUS_TIMEOUT_SECONDS = float(os.getenv("STATUS_TIMEOUT_SECONDS", "8"))
COMMAND_MAX_AGE_SECONDS = float(os.getenv("COMMAND_MAX_AGE_SECONDS", "10"))

# Camera
CAMERA_URL = os.getenv("CAMERA_URL", "http://127.0.0.1:8081/stream")
CAMERA_HFOV_DEG = float(os.getenv("CAMERA_HFOV_DEG", "30"))
# Lens above the floor; used to estimate where a seen object stands.
CAMERA_HEIGHT_CM = float(os.getenv("CAMERA_HEIGHT_CM", "9.5"))
# Wait this long after a movement: the body must stop swaying before we look.
SETTLE_SECONDS = float(os.getenv("SETTLE_SECONDS", "0.5"))
# The real camera keeps 4 pictures in a queue, so the next 4 that arrive may be old.
CAMERA_QUEUE = int(os.getenv("CAMERA_QUEUE", "4"))

# VLM (any OpenAI-compatible endpoint)
VLM_BASE_URL = os.getenv("VLM_BASE_URL", "http://127.0.0.1:11434/v1")
VLM_MODEL = os.getenv("VLM_MODEL", "").strip()
VLM_API_KEY = os.getenv("VLM_API_KEY", "ollama")
VLM_REASONING_EFFORT = os.getenv("VLM_REASONING_EFFORT", "").strip()
VLM_TIMEOUT_SECONDS = float(os.getenv("VLM_TIMEOUT_SECONDS", "20"))
VLM_PRICE_INPUT = float(os.getenv("VLM_PRICE_INPUT", "0"))
VLM_PRICE_OUTPUT = float(os.getenv("VLM_PRICE_OUTPUT", "0"))

# Hunt behaviour. Start: middle of one side of the square arena, nose inwards.
ARENA_CM = float(os.getenv("ARENA_CM", "200"))
START_FROM_EDGE_CM = float(os.getenv("START_FROM_EDGE_CM", "25"))
MAX_STEPS = int(os.getenv("MAX_STEPS", "60"))
MAX_SECONDS = float(os.getenv("MAX_SECONDS", "300"))
# At this distance the laptop stops walking forward. Keep it above SAFE_DISTANCE_CM
# in esp32/main.py, which is the hard reflex on the dog itself.
CLEARANCE_CM = float(os.getenv("CLEARANCE_CM", "22"))
# Ask the VLM after this many consecutive looks without blue.
VLM_EVERY_EMPTY_LOOKS = int(os.getenv("VLM_EVERY_EMPTY_LOOKS", "3"))
FORWARD_STEP_CM = float(os.getenv("FORWARD_STEP_CM", "20"))
BACKWARD_STEP_CM = float(os.getenv("BACKWARD_STEP_CM", "12"))
TURN_STEP_DEG = float(os.getenv("TURN_STEP_DEG", "25"))

# MockRobot
MOCK_HTTP_PORT = int(os.getenv("MOCK_HTTP_PORT", "8081"))
# Simulated seconds per real second.
MOCK_SPEED = float(os.getenv("MOCK_SPEED", "4"))

RUNS_DIR = ROOT / "runs"
CALIBRATION_FILE = ROOT / "calibration.json"

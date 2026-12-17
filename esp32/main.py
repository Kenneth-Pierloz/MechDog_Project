"""MicroPython program for the MechDog (ESP32).

Request:  "<id> <COMMAND>[:<seconds>]"    e.g. "a1b2c3d4 FORWARD:0.50"
Reply:    JSON with the same id, sent when the action has ENDED.

The loop never sleeps during a movement. That is what makes the obstacle reflex
and the emergency stop work while the dog walks.
"""
import json
import socket
import time

UDP_PORT = 5005
MAX_DURATION = 2.0       # Must match MAX_DURATION_S in models.py.
SAFE_DISTANCE_CM = 15    # Hard reflex; independent of laptop, broker and VLM.
MAX_TILT_DEG = 50
MAX_INVALID_READINGS = 3
LOOP_MS = 20

# (step length in mm, turn angle in degrees). A turn is a forward arc: the gait
# needs a step length, so the obstacle reflex guards turns as well.
MOVEMENTS = {
    "FORWARD": (40, 0),
    "BACKWARD": (-40, 0),
    "TURN_LEFT": (50, 20),
    "TURN_RIGHT": (50, -20),
}

OFF = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (250, 200, 0)


class DogServer:
    def __init__(self, dog, sonar, buzzer, imu, sock):
        self.dog = dog
        self.sonar = sonar
        self.buzzer = buzzer
        self.imu = imu
        self.sock = sock
        self.sock.setblocking(False)
        self.motion = None      # (request id, address, start tick, duration ms, guarded)
        self.invalid_readings = 0
        self.latched = False    # True after STOP: refuse movement until RESET.

    # --- Sensors -------------------------------------------------------------

    def read_distance(self):
        """Distance in cm, or None without a valid measurement."""
        try:
            distance = self.sonar.getDistance()
        except OSError:
            return None
        return distance if distance and distance > 0 else None

    def median_distance(self):
        readings = []
        for _ in range(5):
            distance = self.read_distance()
            if distance is not None:
                readings.append(distance)
            time.sleep_ms(10)
        if not readings:
            return None
        return sorted(readings)[len(readings) // 2]

    def is_upright(self):
        try:
            angles = self.imu.read_angle()
            return abs(angles[0]) < MAX_TILT_DEG and abs(angles[1]) < MAX_TILT_DEG
        except (OSError, AttributeError, TypeError, IndexError):
            return None

    def path_blocked(self):
        """One short reading is enough to stop; repeated silence counts as blocked."""
        distance = self.read_distance()
        if distance is None:
            self.invalid_readings += 1
            return self.invalid_readings >= MAX_INVALID_READINGS
        self.invalid_readings = 0
        return distance < SAFE_DISTANCE_CM

    # --- Output --------------------------------------------------------------

    def set_light(self, color):
        try:
            self.sonar.setRGB(0, color[0], color[1], color[2])
        except OSError:
            pass                # A failing LED must never block a stop.

    def reply(self, request_id, address, ok, result, detail="", moved_ms=0):
        message = {"id": request_id, "ok": ok, "result": result, "detail": detail,
                   "moved_s": moved_ms / 1000, "distance_cm": self.median_distance(),
                   "upright": self.is_upright()}
        try:
            self.sock.sendto(json.dumps(message).encode(), address)
        except OSError:
            print("Reply lost:", message)

    # --- Commands ------------------------------------------------------------

    def end_motion(self, result):
        """Halt first, report afterwards."""
        self.dog.move(0, 0)
        if self.motion is None:
            return
        request_id, address, started, _, _ = self.motion
        self.motion = None
        moved_ms = time.ticks_diff(time.ticks_ms(), started)
        self.set_light(OFF if result == "done" else RED)
        self.reply(request_id, address, True, result, moved_ms=moved_ms)

    def emergency_stop(self, request_id, address):
        self.latched = True
        self.end_motion("stopped")
        self.dog.set_default_pose()
        self.set_light(RED)
        self.reply(request_id, address, True, "stopped")

    def start_motion(self, request_id, address, name, seconds_text):
        if self.latched:
            self.reply(request_id, address, True, "stopped", "latched; send RESET")
            return
        if self.motion is not None:
            self.reply(request_id, address, False, "error", "busy")
            return
        try:
            seconds = float(seconds_text)
        except ValueError:
            seconds = 0
        if not 0.1 <= seconds <= MAX_DURATION:
            self.reply(request_id, address, False, "error", "invalid duration")
            return
        step, angle = MOVEMENTS[name]
        guarded = step > 0
        self.invalid_readings = 0
        if guarded and self.path_blocked():
            self.set_light(RED)
            self.reply(request_id, address, True, "obstacle")
            return
        self.set_light(YELLOW)
        self.motion = (request_id, address, time.ticks_ms(), int(seconds * 1000), guarded)
        self.dog.move(step, angle)

    def handle(self, text, address):
        request_id, _, command = text.strip().partition(" ")
        name, _, argument = command.partition(":")
        if name == "STOP":
            self.emergency_stop(request_id, address)
        elif name in MOVEMENTS:
            self.start_motion(request_id, address, name, argument)
        elif name == "SENSE":
            self.reply(request_id, address, True, "done")
        elif name == "RESET":
            self.latched = False
            self.dog.set_default_pose()
            self.set_light(OFF)
            self.reply(request_id, address, True, "done")
        elif name == "SIGNAL_THINKING":
            self.set_light(BLUE)
            self.reply(request_id, address, True, "done")
        elif name == "SIGNAL_FOUND":
            self.set_light(GREEN)
            for tone in (800, 1000, 1200):
                self.buzzer.playTone(tone, 150, True)
            self.reply(request_id, address, True, "done")
        else:
            self.reply(request_id, address, False, "error", "unknown command")

    # --- Loop ----------------------------------------------------------------

    def poll(self):
        """One iteration: messages first, so a stop always beats the sensors."""
        while True:
            try:
                data, address = self.sock.recvfrom(128)
            except OSError:
                break           # Nothing waiting.
            try:
                self.handle(data.decode(), address)
            except UnicodeError:
                print("Ignored unreadable packet")
        if self.motion is None:
            return
        _, _, started, duration_ms, guarded = self.motion
        if guarded and self.path_blocked():
            self.end_motion("obstacle")
        elif time.ticks_diff(time.ticks_ms(), started) >= duration_ms:
            self.end_motion("done")


def connect_wifi():
    import network
    from wifi_config import SSID, PASSWORD

    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if not wlan.isconnected():
        print("Connecting to", SSID)
        wlan.connect(SSID, PASSWORD)
        for _ in range(40):
            if wlan.isconnected():
                break
            time.sleep_ms(500)
    if not wlan.isconnected():
        raise RuntimeError("Wi-Fi connection failed (hotspot on 2.4 GHz?)")
    print("Robot IP:", wlan.ifconfig()[0])


def main():
    # Hardware imports live here so the class above can be tested on a laptop.
    import Hiwonder
    import Hiwonder_IIC
    from HW_MechDog import MechDog

    dog = MechDog()
    dog.move(0, 0)
    dog.set_default_pose()
    sonar = Hiwonder_IIC.I2CSonar(Hiwonder_IIC.IIC(1))
    connect_wifi()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    server = DogServer(dog, sonar, Hiwonder.Buzzer(), Hiwonder_IIC.MPU(), sock)
    print("Listening on UDP port", UDP_PORT)
    try:
        while True:
            server.poll()
            time.sleep_ms(LOOP_MS)
    finally:
        dog.move(0, 0)
        sock.close()


if __name__ == "__main__":
    main()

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
# Measured on the real sensor: asked again within 20 ms, 60 % of the answers are the
# error values 6142.3 or 6553.5. At 100 ms apart that is 10 %.
MAX_RANGE_CM = 500
SONAR_INTERVAL_MS = 100
MAX_SILENCE_MS = 500     # No valid distance for this long counts as an obstacle.
MAX_TILT_DEG = 50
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


def too_close(distance):
    """One short reading is enough; no valid distance counts as an obstacle."""
    return distance is None or distance < SAFE_DISTANCE_CM


class DogServer:
    def __init__(self, dog, sonar, buzzer, imu, sock):
        self.dog = dog
        self.sonar = sonar
        self.buzzer = buzzer
        self.imu = imu
        self.sock = sock
        self.sock.setblocking(False)
        self.motion = None      # (request id, address, start tick, duration ms, guarded)
        self.distance = None    # Last valid distance in cm, and when it was measured.
        self.distance_at = self.measured_at = time.ticks_ms()
        self.latched = False    # True after STOP: refuse movement until RESET.

    # --- Sensors -------------------------------------------------------------

    def read_distance(self):
        """Distance in cm, or None without a valid measurement."""
        self.measured_at = time.ticks_ms()
        try:
            distance = self.sonar.getDistance()
        except OSError:
            return None
        if not 0 < distance <= MAX_RANGE_CM:
            return None
        self.distance = distance
        self.distance_at = self.measured_at
        return distance

    def current_distance(self):
        """The last valid distance, or None if that is too long ago."""
        if time.ticks_diff(time.ticks_ms(), self.distance_at) > MAX_SILENCE_MS:
            return None
        return self.distance

    def fresh_distance(self, count):
        """Median of new readings. Takes time, so only while the dog stands still."""
        readings = []
        for _ in range(count + 4):
            time.sleep_ms(SONAR_INTERVAL_MS)
            distance = self.read_distance()
            if distance is not None:
                readings.append(distance)
                if len(readings) == count:
                    break
        return sorted(readings)[len(readings) // 2] if readings else None

    def is_upright(self):
        try:
            angles = self.imu.read_angle()
            return abs(angles[0]) < MAX_TILT_DEG and abs(angles[1]) < MAX_TILT_DEG
        except (OSError, AttributeError, TypeError, IndexError):
            return None

    # --- Output --------------------------------------------------------------

    def set_light(self, color):
        try:
            self.sonar.setRGB(0, color[0], color[1], color[2])
        except OSError:
            pass                # A failing LED must never block a stop.

    def reply(self, request_id, address, ok, result, detail="", moved_ms=0):
        message = {"id": request_id, "ok": ok, "result": result, "detail": detail,
                   "moved_s": moved_ms / 1000, "distance_cm": self.current_distance(),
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
        if guarded and too_close(self.fresh_distance(1)):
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
            if self.motion is None:
                self.distance = self.fresh_distance(3)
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
        if time.ticks_diff(time.ticks_ms(), self.measured_at) >= SONAR_INTERVAL_MS:
            self.read_distance()
        if self.motion is None:
            return
        _, _, started, duration_ms, guarded = self.motion
        if guarded and too_close(self.current_distance()):
            self.end_motion("obstacle")
        elif time.ticks_diff(time.ticks_ms(), started) >= duration_ms:
            self.end_motion("done")


def connect_wifi():
    """Keep trying: without a cable, a program that gave up can only be restarted by hand."""
    import network
    from wifi_config import SSID, PASSWORD

    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    while not wlan.isconnected():
        print("Connecting to", SSID, "(hotspot on 2.4 GHz?)")
        try:
            wlan.disconnect()
            wlan.connect(SSID, PASSWORD)
        except OSError as error:
            print("Wi-Fi:", error)
        for _ in range(20):
            if wlan.isconnected():
                break
            time.sleep_ms(500)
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

"""MicroPython program for the MechDog (ESP32).

Request:  "<id> <COMMAND>[:<seconds>[:<degrees>[:C]]]"    e.g. "a1b2c3d4 TURN_LEFT:2.00:35"
          A turn ends at the angle or at the time, whichever comes first.
          C: the camera saw free floor, so a silent sonar does not stop the turn.
Reply:    JSON with the same id, sent when the action has ENDED.

The laptop repeats a request until it has the answer, because Wi-Fi loses packets.
A known id is therefore never executed again: the dog only repeats its answer.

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
REMEMBERED_ANSWERS = 16

# (step length in mm, turn angle in degrees). The gait needs a step length, so a turn is
# an arc, forward or backward. The obstacle reflex guards the forward ones as well.
# Measured: about 10 to 13 degrees/s at best, whatever the step length.
MOVEMENTS = {
    "FORWARD": (40, 0),
    "BACKWARD": (-40, 0),
    # Forward while the camera sees the target straight ahead on the floor, so with nothing
    # in between. Only then may the sonar be silent: an open room gives no echo at all.
    # A real echo within SAFE_DISTANCE_CM still stops it at once.
    "APPROACH": (40, 0),
    "TURN_LEFT": (30, 30),
    "TURN_RIGHT": (30, -30),
    "BACK_LEFT": (-40, 30),      # The nose turns left while walking backward.
    "BACK_RIGHT": (-40, -30),
}

OFF = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (250, 200, 0)


def too_close(distance, silence_allowed=False):
    """One short reading is enough; no valid distance counts as an obstacle as well,
    except during APPROACH."""
    if distance is None:
        return not silence_allowed
    return distance < SAFE_DISTANCE_CM


class DogServer:
    def __init__(self, dog, sonar, buzzer, imu, sock):
        self.dog = dog
        self.sonar = sonar
        self.buzzer = buzzer
        self.imu = imu
        self.sock = sock
        self.sock.setblocking(False)
        self.motion = None      # (request id, address, start tick, duration ms, guarded, degrees)
        self.silence_allowed = False
        self.yaw = 0.0          # Degrees turned since the start of the motion; left is positive.
        self.yaw_at = time.ticks_ms()
        self.gyro_bias = self.measure_gyro_bias()
        self.distance = None    # Last valid distance in cm, and when it was measured.
        self.distance_at = self.measured_at = time.ticks_ms()
        self.answers = []       # The last (request id, answer) pairs.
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

    def read_gyro(self):
        """Turning speed in degrees per second, left positive, or None."""
        try:
            return self.imu.read_gyro_data()[2]
        except (OSError, AttributeError, TypeError, IndexError):
            return None

    def measure_gyro_bias(self):
        """What the gyro reads while the dog stands still."""
        readings = []
        for _ in range(50):
            speed = self.read_gyro()
            if speed is not None:
                readings.append(speed)
            time.sleep_ms(5)
        return sum(readings) / len(readings) if readings else None

    def track_yaw(self):
        now = time.ticks_ms()
        speed = self.read_gyro()
        if speed is not None and self.gyro_bias is not None:
            self.yaw += (speed - self.gyro_bias) * time.ticks_diff(now, self.yaw_at) / 1000
        self.yaw_at = now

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

    def reply(self, request_id, address, ok, result, detail="", moved_ms=0, turned=None):
        message = {"id": request_id, "ok": ok, "result": result, "detail": detail,
                   "moved_s": moved_ms / 1000, "distance_cm": self.current_distance(),
                   "upright": self.is_upright(), "turned_deg": turned}
        answer = json.dumps(message).encode()
        self.answers = self.answers[1 - REMEMBERED_ANSWERS:] + [(request_id, answer)]
        self.send(answer, address)

    def send(self, answer, address):
        try:
            self.sock.sendto(answer, address)
        except OSError:
            pass                # The laptop asks again.

    def is_repeated(self, request_id, address):
        """Deal with a request that was received before."""
        if self.motion is not None and self.motion[0] == request_id:
            return True         # Still walking; the answer follows at the end.
        for known_id, answer in self.answers:
            if known_id == request_id:
                self.send(answer, address)
                return True
        return False

    # --- Commands ------------------------------------------------------------

    def end_motion(self, result):
        """Halt first, report afterwards."""
        self.dog.move(0, 0)
        if self.motion is None:
            return
        request_id, address, started = self.motion[:3]
        self.motion = None
        moved_ms = time.ticks_diff(time.ticks_ms(), started)
        self.set_light(OFF if result == "done" else RED)
        turned = None if self.gyro_bias is None else round(self.yaw, 1)
        self.reply(request_id, address, True, result, moved_ms=moved_ms, turned=turned)

    def emergency_stop(self, request_id, address):
        self.latched = True
        self.end_motion("stopped")
        self.dog.set_default_pose()
        self.set_light(RED)
        self.reply(request_id, address, True, "stopped")

    def start_motion(self, request_id, address, name, argument):
        if self.latched:
            self.reply(request_id, address, True, "stopped", "latched; send RESET")
            return
        if self.motion is not None:
            self.reply(request_id, address, False, "error", "busy")
            return
        seconds_text, _, rest = argument.partition(":")
        degrees_text, _, flag = rest.partition(":")
        try:
            seconds = float(seconds_text)
            degrees = float(degrees_text or 0)
        except ValueError:
            seconds = degrees = 0
        if not 0.1 <= seconds <= MAX_DURATION:
            self.reply(request_id, address, False, "error", "invalid duration")
            return
        step, angle = MOVEMENTS[name]
        guarded = step > 0
        self.silence_allowed = name == "APPROACH" or (name.startswith("TURN_") and flag == "C")
        if guarded and too_close(self.fresh_distance(1), self.silence_allowed):
            self.set_light(RED)
            self.reply(request_id, address, True, "obstacle")
            return
        self.set_light(YELLOW)
        self.motion = (request_id, address, time.ticks_ms(), int(seconds * 1000), guarded,
                       degrees)
        self.yaw, self.yaw_at = 0.0, time.ticks_ms()
        self.dog.move(step, angle)

    def handle(self, text, address):
        request_id, _, command = text.strip().partition(" ")
        if self.is_repeated(request_id, address):
            return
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
        self.track_yaw()
        _, _, started, duration_ms, guarded, degrees = self.motion
        if guarded and too_close(self.current_distance(), self.silence_allowed):
            self.end_motion("obstacle")
        elif degrees and abs(self.yaw) >= degrees:
            self.end_motion("done")
        elif time.ticks_diff(time.ticks_ms(), started) >= duration_ms:
            self.end_motion("done")


def connect_wifi():
    """Keep trying: without a cable, a program that gave up can only be restarted by hand."""
    import network
    from wifi_config import SSID, PASSWORD

    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    # Power saving switches the radio off between packets. On the real dog that lost
    # about 1 in 5 packets, and every one of them could be the emergency stop.
    wlan.config(pm=wlan.PM_NONE)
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

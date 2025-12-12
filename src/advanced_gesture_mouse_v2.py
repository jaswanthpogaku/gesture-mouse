# src/advanced_gesture_mouse_v2.py
"""
Advanced Gesture Mouse v2 (fixed)
- Multi-hand, Kalman-like smoothing, swipe gestures, scroll/zoom/drag/right-click
- HUD overlay, optional voice commands (activate/deactivate), screenshot, volume control
- Uses MediaPipe, OpenCV, PyAutoGUI. Optional: pycaw for Windows volume.
"""

import time
import math
import threading
import queue
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# Optional/extra packages for features
try:
    import speech_recognition as sr
    import pyttsx3
    VOICE_AVAILABLE = True
except Exception:
    VOICE_AVAILABLE = False

try:
    # Windows volume control via pycaw
    from ctypes import POINTER, cast
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    PYCAW_AVAILABLE = True
except Exception:
    PYCAW_AVAILABLE = False

try:
    import keyboard
    KEYBOARD_AVAILABLE = True
except Exception:
    KEYBOARD_AVAILABLE = False

# ---------------- CONFIG ----------------
CAMERA_INDEX = 0
SMOOTHING = 4               # smoothing factor (higher => smoother)
CLICK_THRESH = 0.06         # normalized dist for pinch click
RIGHT_CLICK_THRESH = 0.06
DRAG_THRESH = 0.055
SWIPE_MIN_DIST = 0.18       # min normalized motion for swipe
SWIPE_DEBOUNCE = 0.5        # seconds between swipes
SCROLL_SPEED = 500          # amount for pyautogui.scroll; tuned in code
SHOW_FPS = True
VOICE_ENABLED = VOICE_AVAILABLE
USE_PYCAW = PYCAW_AVAILABLE

pyautogui.FAILSAFE = False
SCREEN_W, SCREEN_H = pyautogui.size()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


# ---------------- Simple Low-pass smoother ----------------
class LowPassFilter:
    def __init__(self, alpha=0.5):
        # alpha between 0..1 (higher -> responds faster)
        self.alpha = alpha
        self.x = None
        self.y = None

    def update(self, nx, ny):
        if self.x is None:
            self.x, self.y = nx, ny
        else:
            self.x = self.x + (nx - self.x) * self.alpha
            self.y = self.y + (ny - self.y) * self.alpha
        return self.x, self.y


# ---------------- Hand tracker datatypes ----------------
@dataclass
class HandInfo:
    handedness: str
    landmarks: np.ndarray  # (21, 3) normalized


# ---------------- HandTracker ----------------
class HandTracker:
    def __init__(self, max_hands=2, detection_conf=0.6, tracking_conf=0.6):
        self.hands = mp_hands.Hands(max_num_hands=max_hands,
                                     min_detection_confidence=detection_conf,
                                     min_tracking_confidence=tracking_conf)

    def process(self, frame) -> Dict[str, HandInfo]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True
        hand_dict: Dict[str, HandInfo] = {}
        if results.multi_hand_landmarks and results.multi_handedness:
            for lm, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handed.classification[0].label  # "Left" / "Right"
                lm_arr = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
                hand_dict[label] = HandInfo(handedness=label, landmarks=lm_arr)
        return hand_dict

    @staticmethod
    def draw(frame, hands: Dict[str, HandInfo]):
        from mediapipe.framework.formats import landmark_pb2
        for info in hands.values():
            lm_list = []
            for x, y, z in info.landmarks:
                lm = landmark_pb2.NormalizedLandmark()
                lm.x, lm.y, lm.z = float(x), float(y), float(z)
                lm_list.append(lm)
            lm_obj = landmark_pb2.NormalizedLandmarkList(landmark=lm_list)
            mp_draw.draw_landmarks(frame, lm_obj, mp_hands.HAND_CONNECTIONS)

    @staticmethod
    def pixel(frame, hand: HandInfo, idx: int) -> Tuple[int, int]:
        h, w, _ = frame.shape
        x, y, _ = hand.landmarks[idx]
        return int(x * w), int(y * h)


# ---------------- Gesture classifier (rule-based) ----------------
class GestureClassifier:
    def __init__(self):
        self.tip_ids = [4, 8, 12, 16, 20]

    def finger_up_ratios(self, hand: HandInfo):
        wrist = hand.landmarks[0][:2]
        tips = hand.landmarks[self.tip_ids, :2]
        dists = np.linalg.norm(tips - wrist, axis=1)
        maxd = max(np.max(dists), 1e-6)
        return dists / maxd

    def predict(self, hand: HandInfo) -> str:
        ratios = self.finger_up_ratios(hand)
        thumb, idx, mid, ring, pinky = ratios
        up = ratios > 0.55
        n_up = int(np.sum(up))
        # FIST
        if n_up <= 1:
            return "FIST"
        # OPEN
        if n_up >= 4 and idx > 0.6:
            return "OPEN"
        # TWO_FINGERS
        if up[1] and up[2] and not up[3] and not up[4]:
            return "TWO_FINGERS"
        # PINCH (thumb-index)
        ttip = hand.landmarks[4][:2]
        itip = hand.landmarks[8][:2]
        if np.linalg.norm(ttip - itip) < 0.08 and idx > 0.5:
            return "PINCH"
        # MID_PINCH (thumb-middle)
        mtip = hand.landmarks[12][:2]
        if np.linalg.norm(ttip - mtip) < 0.08 and mid > 0.5:
            return "MID_PINCH"
        return "UNKNOWN"


_prev = {"x": None, "y": None}
lpf = LowPassFilter(alpha=0.6)


def move_cursor(norm_x, norm_y):
    tx = int(norm_x * SCREEN_W)
    ty = int(norm_y * SCREEN_H)
    if _prev["x"] is None:
        _prev["x"], _prev["y"] = tx, ty
    curx = _prev["x"] + (tx - _prev["x"]) / SMOOTHING
    cury = _prev["y"] + (ty - _prev["y"]) / SMOOTHING
    _prev["x"], _prev["y"] = curx, cury
    pyautogui.moveTo(int(curx), int(cury))


def left_click():
    pyautogui.click()


def right_click():
    pyautogui.click(button="right")


def start_drag():
    pyautogui.mouseDown()


def stop_drag():
    pyautogui.mouseUp()


def take_screenshot():
    im = pyautogui.screenshot()
    ts = int(time.time())
    path = f"screenshot_{ts}.png"
    im.save(path)
    print("[SCREENSHOT] saved:", path)


# use pycaw for robust volume control on Windows
def change_volume(delta_steps: int):
    if USE_PYCAW:
        sessions = AudioUtilities.GetSpeakers()
        interface = sessions.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        cur = volume.GetMasterVolumeLevel()
        volume.SetMasterVolumeLevel(cur + delta_steps * 1.0, None)
    else:
        if KEYBOARD_AVAILABLE:
            if delta_steps > 0:
                for _ in range(delta_steps):
                    keyboard.send("volume up")
            else:
                for _ in range(-delta_steps):
                    keyboard.send("volume down")
        else:
            print("[VOLUME] pycaw/keyboard not available; cannot change volume.")


# ---------------- Swipe detector ----------------
class SwipeDetector:
    def __init__(self, min_dist=SWIPE_MIN_DIST, debounce=SWIPE_DEBOUNCE):
        self.min_dist = min_dist
        self.debounce = debounce
        self.last_time = 0
        self.anchor_x = None

    def update(self, x_norm):
        now = time.time()
        triggered = None
        if self.anchor_x is None:
            self.anchor_x = x_norm
            return None
        dx = x_norm - self.anchor_x
        if abs(dx) > self.min_dist and (now - self.last_time) > self.debounce:
            self.last_time = now
            triggered = "LEFT" if dx < 0 else "RIGHT"
            self.anchor_x = x_norm
        self.anchor_x = self.anchor_x * 0.9 + x_norm * 0.1
        return triggered


# ---------------- Voice thread (optional) ----------------
class VoiceWorker(threading.Thread):
    def __init__(self, cmd_queue: queue.Queue):
        super().__init__(daemon=True)
        self.q = cmd_queue
        if VOICE_AVAILABLE:
            self.recognizer = sr.Recognizer()
            self.mic = sr.Microphone()
            self.tts = pyttsx3.init()
        else:
            self.recognizer = None

    def run(self):
        if not VOICE_AVAILABLE:
            print("[VOICE] not available (missing packages).")
            return
        with self.mic as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
        print("[VOICE] listening started.")
        while True:
            try:
                with self.mic as source:
                    audio = self.recognizer.listen(source, phrase_time_limit=3)
                text = self.recognizer.recognize_google(audio).lower()
                print("[VOICE] heard:", text)
                if "activate" in text:
                    self.q.put(("activate", None))
                    try:
                        self.tts.say("Activated")
                        self.tts.runAndWait()
                    except Exception:
                        pass
                elif "deactivate" in text or "stop" in text:
                    self.q.put(("deactivate", None))
                    try:
                        self.tts.say("Deactivated")
                        self.tts.runAndWait()
                    except Exception:
                        pass
                elif "screenshot" in text:
                    self.q.put(("screenshot", None))
                    try:
                        self.tts.say("Screenshot taken")
                        self.tts.runAndWait()
                    except Exception:
                        pass
            except Exception:
                continue


# ---------------- MAIN ----------------
def main():
    # IMPORTANT: declare global because we toggle it inside this function
    global VOICE_ENABLED

    cap = cv2.VideoCapture(CAMERA_INDEX)
    tracker = HandTracker()
    classifier = GestureClassifier()
    swipe_detector = SwipeDetector()

    voice_q = queue.Queue()
    if VOICE_ENABLED and VOICE_AVAILABLE:
        vw = VoiceWorker(voice_q)
        vw.start()
    else:
        if VOICE_ENABLED and not VOICE_AVAILABLE:
            print("[VOICE] voice requested but missing dependencies; disabling voice.")
            VOICE_ENABLED = False

    mode_active = False
    dragging = False

    prev_time = time.time()
    fps = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera error")
            break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        hands = tracker.process(frame)
        tracker.draw(frame, hands)

        # process voice queue
        while not voice_q.empty():
            cmd, _ = voice_q.get()
            if cmd == "activate":
                mode_active = True
            elif cmd == "deactivate":
                mode_active = False
            elif cmd == "screenshot":
                take_screenshot()

        # left and right hands
        right = hands.get("Right")
        left = hands.get("Left")

        gesture_label = "NONE"
        mode_label = "IDLE" if not mode_active else "ACTIVE"

        # left controls mode/scroll/zoom
        scroll_mode = False
        if left is not None:
            left_g = classifier.predict(left)
            if left_g == "OPEN":
                mode_active = True
            elif left_g == "FIST":
                mode_active = False
                dragging = False

            if mode_active and left_g == "TWO_FINGERS":
                scroll_mode = True

        # right hand controls pointer/click/drag/swipe/other
        if right is not None and mode_active:
            # pointer
            rx, ry, _ = right.landmarks[8]  # normalized
            sx, sy = lpf.update(rx, ry)
            move_cursor(sx, sy)

            # swipe detection (index x)
            swipe = swipe_detector.update(rx)
            if swipe == "LEFT":
                if KEYBOARD_AVAILABLE:
                    keyboard.send("alt+tab")
                else:
                    print("[SWIPE] LEFT triggered")
            elif swipe == "RIGHT":
                if KEYBOARD_AVAILABLE:
                    keyboard.send("alt+tab")
                else:
                    print("[SWIPE] RIGHT triggered")

            # gestures
            rg = classifier.predict(right)
            gesture_label = rg
            ttip = right.landmarks[4][:2]
            itip = right.landmarks[8][:2]
            mtip = right.landmarks[12][:2]

            pinch_d = float(np.linalg.norm(ttip - itip))
            mid_pinch_d = float(np.linalg.norm(ttip - mtip))

            left_click_now = pinch_d < CLICK_THRESH
            right_click_now = mid_pinch_d < RIGHT_CLICK_THRESH

            # left click (single)
            if left_click_now and not dragging and not getattr(main, "_last_left_click", False):
                pyautogui.click()
                main._last_left_click = True
            elif not left_click_now:
                main._last_left_click = False

            # drag start/end
            if left_click_now and not dragging:
                start_drag()
                dragging = True
            if dragging and not left_click_now:
                stop_drag()
                dragging = False

            # right click
            if right_click_now and not getattr(main, "_last_right_click", False):
                pyautogui.click(button="right")
                main._last_right_click = True
            elif not right_click_now:
                main._last_right_click = False

        # scroll: left two-fingers
        if left is not None and mode_active and scroll_mode:
            idx_y = left.landmarks[8][1]
            if not hasattr(main, "_prev_scroll"):
                main._prev_scroll = idx_y
            dy = main._prev_scroll - idx_y
            if abs(dy) > 0.01:
                scroll_amount = int(dy * SCROLL_SPEED)
                pyautogui.scroll(scroll_amount)
                main._prev_scroll = idx_y

        # both hands zoom (index distance)
        if left is not None and right is not None and mode_active:
            lidx = left.landmarks[8][:2]
            ridx = right.landmarks[8][:2]
            dist = float(np.linalg.norm(lidx - ridx))
            if not hasattr(main, "_last_zoom"):
                main._last_zoom = dist
            else:
                delta = dist - main._last_zoom
                if abs(delta) > 0.03:
                    if delta > 0:
                        pyautogui.hotkey("ctrl", "+")
                    else:
                        pyautogui.hotkey("ctrl", "-")
                    main._last_zoom = dist

        # HUD overlay
        if SHOW_FPS:
            curr = time.time()
            fps = 1.0 / (curr - prev_time) if curr != prev_time else fps
            prev_time = curr
            cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.rectangle(frame, (5, 45), (340, 160), (0, 0, 0), -1)
        cv2.putText(frame, f"MODE: {mode_label}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"GESTURE: {gesture_label}", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        if getattr(main, "_last_left_click", False) or getattr(main, "_last_right_click", False):
            cv2.putText(frame, "CLICK", (10, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if dragging:
            cv2.putText(frame, "DRAGGING", (10, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 200), 2)

        cv2.imshow("Advanced Gesture Mouse v2", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break
        # voice toggle via 'v' key
        if key == ord("v"):
            # declare global to modify module-level flag
            VOICE_ENABLED = not VOICE_ENABLED
            if VOICE_ENABLED and VOICE_AVAILABLE:
                vw = VoiceWorker(voice_q)
                vw.start()
            elif VOICE_ENABLED and not VOICE_AVAILABLE:
                print("[VOICE] requested but dependencies missing; cannot enable voice.")
                VOICE_ENABLED = False

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

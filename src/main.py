import time
import math

import cv2
import mediapipe as mp
import pyautogui


# ------------- CONFIG -------------
CAMERA_INDEX = 0          # usually 0 is default webcam
SMOOTHING = 5             # higher => smoother but more lag
CLICK_DISTANCE = 35       # pixels between thumb & index for click
SHOW_FPS = True

pyautogui.FAILSAFE = False
SCREEN_W, SCREEN_H = pyautogui.size()


# ------------- HAND TRACKER CLASS -------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


class HandTracker:
    def __init__(self, max_hands=1, detection_conf=0.7, tracking_conf=0.7):
        self.hands = mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )

    def process(self, frame):
        """Run mediapipe and return results."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True
        return results

    def draw_hand(self, frame, results):
        """Draw hand landmarks on the frame."""
        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand_lms, mp_hands.HAND_CONNECTIONS
                )

    def get_landmark_pixel(self, frame, results, landmark_index, hand_no=0):
        """Return (x, y) pixel coords of given landmark (e.g., 8 = index tip)."""
        h, w, _ = frame.shape
        if not results.multi_hand_landmarks:
            return None

        hand = results.multi_hand_landmarks[hand_no]
        lm = hand.landmark[landmark_index]
        return int(lm.x * w), int(lm.y * h)

    def distance_between(self, frame, results, id1, id2, hand_no=0):
        """Distance (in pixels) between two landmarks."""
        p1 = self.get_landmark_pixel(frame, results, id1, hand_no)
        p2 = self.get_landmark_pixel(frame, results, id2, hand_no)
        if p1 is None or p2 is None:
            return None
        x1, y1 = p1
        x2, y2 = p2
        return math.hypot(x2 - x1, y2 - y1)


# ------------- MOUSE CONTROL HELPERS -------------
_prev_x = None
_prev_y = None


def move_cursor(norm_x, norm_y, smoothing=5):
    """
    norm_x, norm_y are between 0 and 1 (normalized frame coords).
    Convert them to screen coords and move smoothly.
    """
    global _prev_x, _prev_y

    target_x = int(norm_x * SCREEN_W)
    target_y = int(norm_y * SCREEN_H)

    if _prev_x is None or _prev_y is None:
        _prev_x, _prev_y = target_x, target_y

    cur_x = _prev_x + (target_x - _prev_x) / smoothing
    cur_y = _prev_y + (target_y - _prev_y) / smoothing

    _prev_x, _prev_y = cur_x, cur_y
    pyautogui.moveTo(cur_x, cur_y)


def left_click():
    pyautogui.click()


# ------------- MAIN LOOP -------------
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    tracker = HandTracker()

    prev_time = time.time()
    clicked_last_frame = False

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to read from camera.")
            break

        # Mirror the frame for natural interaction
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        results = tracker.process(frame)
        tracker.draw_hand(frame, results)

        if results.multi_hand_landmarks:
            # Use index finger tip (landmark 8) for cursor
            idx_pos = tracker.get_landmark_pixel(frame, results, landmark_index=8)
            if idx_pos:
                x, y = idx_pos

                # Draw a circle on the index finger
                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

                # Normalize coordinates and move mouse
                norm_x = x / w
                norm_y = y / h
                move_cursor(norm_x, norm_y, smoothing=SMOOTHING)

            # Distance between thumb tip (4) and index tip (8) for click gesture
            dist = tracker.distance_between(frame, results, 4, 8)
            if dist is not None:
                cv2.putText(
                    frame,
                    f"Dist: {int(dist)}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

                # Simple click logic
                if dist < CLICK_DISTANCE and not clicked_last_frame:
                    left_click()
                    clicked_last_frame = True
                elif dist >= CLICK_DISTANCE:
                    clicked_last_frame = False

        # FPS display
        if SHOW_FPS:
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
            prev_time = curr_time
            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
            )

        cv2.imshow("Gesture Mouse", frame)

        # ESC to exit, Q to exit (optional)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

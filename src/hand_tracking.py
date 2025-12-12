import cv2
import mediapipe as mp
from math import hypot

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
        return hypot(x2 - x1, y2 - y1)

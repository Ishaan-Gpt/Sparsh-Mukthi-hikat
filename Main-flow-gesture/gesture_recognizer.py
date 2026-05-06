import cv2
import numpy as np
import mediapipe as mp


# === Configuration ===
CAM_WIDTH, CAM_HEIGHT = 640, 480
MIN_DET_CONF = 0.7

# Dist thresholds in pixels (scaled by frame dims)
OK_PINCH_THRESH = 35   # thumb-index tip distance for OK/Pinch
FINGER_JOIN_THRESH = 40  # generic proximity threshold


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def _to_px(point, w, h):
    return int(point.x * w), int(point.y * h)


def _dist(a, b, w, h):
    ax, ay = _to_px(a, w, h)
    bx, by = _to_px(b, w, h)
    return float(np.hypot(bx - ax, by - ay))


def fingers_up(lm):
    tips = [4, 8, 12, 16, 20]
    state = []
    # Thumb: compare x coords vs previous joint
    state.append(1 if lm[tips[0]].x < lm[tips[0] - 1].x else 0)
    # Other fingers: tip y < pip y => finger up
    for fid in tips[1:]:
        state.append(1 if lm[fid].y < lm[fid - 2].y else 0)
    return state  # [thumb, index, middle, ring, pinky]


def _angle(a, b, c, w, h):
    ax, ay = _to_px(a, w, h)
    bx, by = _to_px(b, w, h)
    cx, cy = _to_px(c, w, h)
    v1 = np.array([ax - bx, ay - by], dtype=float)
    v2 = np.array([cx - bx, cy - by], dtype=float)
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0:
        return 180.0
    cosang = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def detect_gesture(lm, w, h):
    fu = fingers_up(lm)
    thumb, index, middle, ring, pinky = fu

    # Basic openness checks
    all_open = all(fu)
    only_index = index and not (thumb or middle or ring or pinky)
    only_thumb = thumb and not (index or middle or ring or pinky)

    # Pixel thresholds
    ok_thresh = OK_PINCH_THRESH
    join_thresh = FINGER_JOIN_THRESH

    # Landmark shortcuts
    L = lm
    wrist = L[0]
    tip_thumb, tip_index = L[4], L[8]
    tip_middle, tip_ring, tip_pinky = L[12], L[16], L[20]

    # Distances for patterns
    d_thumb_index = _dist(tip_thumb, tip_index, w, h)
    d_index_middle = _dist(tip_index, tip_middle, w, h)

    # Angles for L-shape (between wrist->thumb_tip and wrist->index_tip)
    ang_L = _angle(tip_thumb, wrist, tip_index, w, h)

    # 1) Open Palm
    if all_open:
        return "Open Palm"

    # 2) Point (Index only)
    if only_index:
        return "Point"

    # 3) L-Shape (Thumb + Index up, others down, approx right angle)
    if thumb and index and not (middle or ring or pinky):
        if 50 <= ang_L <= 120:
            return "L-Shape"

    # 4) OK Sign (thumb-index tips touching/close AND at least middle up)
    if d_thumb_index < ok_thresh and middle:
        return "OK Sign"

    # 5) Pinch (thumb-index pinch, others mostly down)
    if d_thumb_index < ok_thresh and not (middle or ring or pinky):
        return "Pinch"

    # 6) Two Fingers (index + middle up only)
    if index and middle and not (thumb or ring or pinky):
        # Keep them apart to avoid confusing pinch/OK
        if d_index_middle > join_thresh:
            return "Two Fingers"

    # 7) Three Fingers (index + middle + ring up only)
    if index and middle and ring and not (thumb or pinky):
        return "Three Fingers"

    # 8) Thumb Out (thumb only)
    if only_thumb:
        return "Thumb Out"

    return "Unknown"


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if hasattr(cv2, 'CAP_DSHOW') else 0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    with mp_hands.Hands(max_num_hands=1,
                        min_detection_confidence=MIN_DET_CONF,
                        min_tracking_confidence=0.6) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            img = cv2.flip(frame, 1)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = hands.process(img_rgb)

            label = "No Hand"
            if res.multi_hand_landmarks:
                hlm = res.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(img, hlm, mp_hands.HAND_CONNECTIONS)
                gesture = detect_gesture(hlm.landmark, CAM_WIDTH, CAM_HEIGHT)
                label = gesture

            # Overlay label
            cv2.rectangle(img, (10, 10), (260, 60), (0, 0, 0), -1)
            cv2.putText(img, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 255, 0) if label != "Unknown" else (0, 255, 255), 2)

            cv2.imshow("Gesture Recognizer", img)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()



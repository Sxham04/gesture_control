import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time


base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO 
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# State Variables
execution_start_time = 0
execution_duration = 3.0  # Seconds to "lock" the command
current_command = "SEARCHING..."
is_executing = False
ui_color = (200, 200, 200)

def draw_glass_rect(img, pt1, pt2, color, alpha=0.5):
    overlay = img.copy()
    cv2.rectangle(overlay, pt1, pt2, color, -1)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    now = time.time()

    if not is_executing:
        # Only process ML if we aren't currently "busy"
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        timestamp_ms = int(now * 1000)
        result = detector.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            # Precise Finger Logic
            fingers = [1 if lm[i].y < lm[i-2].y else 0 for i in [8, 12, 16, 20]]
            thumb = lm[4].x > lm[3].x if lm[5].x > lm[17].x else lm[4].x < lm[3].x
            total = sum(fingers)

            # Map Gesture
            detected = None
            if total == 0 and not thumb: detected = ("STOP", (80, 80, 255))
            elif total == 4 and thumb: detected = ("FORWARD", (100, 255, 100))
            elif total == 1: detected = ("TURN RIGHT", (255, 200, 0))
            elif total == 2: detected = ("WAVE", (255, 100, 255))
            elif total == 3: detected = ("TURN LEFT", (255, 200, 0))

            if detected:
                current_command, ui_color = detected
                is_executing = True
                execution_start_time = now
    else:
        # We are in the 3-second break period
        elapsed = now - execution_start_time
        if elapsed >= execution_duration:
            is_executing = False
            current_command = "SEARCHING..."
            ui_color = (200, 200, 200)
            
    # if last_detected_landmarks:
    #     for landmark in last_detected_landmarks:
    #         cx, cy = int(landmark.x * w), int(landmark.y * h)
    #         cv2.circle(frame, (cx, cy), 5, ui_color, -1)

    # Top HUD Bar
    frame = draw_glass_rect(frame, (0, 0), (w, 100), (20, 20, 20), alpha=0.6)
    
    # Progress Bar (visualizes the 3-second window)
    if is_executing:
        progress_w = int(w * (1 - (now - execution_start_time) / execution_duration))
        cv2.rectangle(frame, (0, 95), (progress_w, 100), ui_color, -1)
        status_text = "EXECUTING..."
    else:
        status_text = "READY"

    # Command Text
    cv2.putText(frame, f"ACTION: {current_command}", (40, 60), 
                cv2.FONT_HERSHEY_DUPLEX, 1.2, ui_color, 2)
    
    # Status Label
    cv2.putText(frame, status_text, (w - 220, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    cv2.imshow("Gesture Interface v3.0", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

detector.close()
cap.release()
cv2.destroyAllWindows()
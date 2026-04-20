import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import socket
import time

TCP_IP = "127.0.0.1" 
TCP_PORT = 6666 
current_action = ""
MODEL_PATH = 'hand_landmarker.task' 

def send_to_jd(command):
    # Ensure the command has a newline \n at the end!
    message = f"ControlCommand('Auto Position', '{command}')\n"
    
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2)
        s.connect(('127.0.0.1', 6666))
        
        # Send the data
        s.sendall(message.encode('utf-8'))
        
        # Give ARC a moment to pull the data from the buffer
        time.sleep(0.2) 
        
        # Gracefully shut down the connection
        s.shutdown(socket.SHUT_WR)
        s.close()
    except Exception as e:
        print(f"TCP Error: {e}")

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    
    # Use timestamp for video mode
    timestamp_ms = int(time.time() * 1000) if 'time' in globals() else int(cap.get(cv2.CAP_PROP_POS_MSEC))
    
    # Process Frame
    result = detector.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        # Landmarks are now accessed as a list of points
        hand_lms = result.hand_landmarks[0]
        fingers = []
        
        # Thumb Logic
        fingers.append(1 if hand_lms[4].x < hand_lms[3].x else 0)
        
        # 4 Fingers (Tip vs Joint comparison)
        # Tips: 8, 12, 16, 20 | Joints: 6, 10, 14, 18
        for tip, joint in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            fingers.append(1 if hand_lms[tip].y < hand_lms[joint].y else 0)

        total_fingers = sum(fingers)

        new_action = ""
        if total_fingers == 0: new_action = "Stop"
        elif total_fingers == 5: new_action = "Forward"
        elif total_fingers == 2: new_action = "Wave"
        elif total_fingers == 1: new_action = "Turnright"

        if new_action != current_action and new_action != "":
            print(f"Gesture Detected: {new_action}")
            send_to_jd(new_action)
            current_action = new_action

    cv2.imshow("JD Vision Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

detector.close()
cap.release()
cv2.destroyAllWindows()
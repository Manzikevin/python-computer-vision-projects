import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pygame
import time
import os
import urllib.request

# 1. Initialize Pygame mixer for audio playback
pygame.mixer.init()
pygame.mixer.music.load("mysong.mp3")  # Ensure your song file matches this name!
is_playing = False

# 2. Automatically download Google's hand asset if missing
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("📥 Downloading Google Hand Landmarker asset file...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("✅ Download complete.")

# 3. Initialize the modern MediaPipe Tasks API
BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)
detector = HandLandmarker.create_from_options(options)

# 4. Start Webcam capture
cap = cv2.VideoCapture(0)
print("\n🚀 System Ready!")
print("✋ Raise an OPEN HAND (5 fingers) to PLAY.")
print("✊ Make a FIST (0 fingers) to PAUSE.")
print("Press 'q' in the video window to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    # Mirror the image for intuitive tracking
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    # Tasks API uses RGB formats
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Generate timestamp sequence in milliseconds
    timestamp = int(time.time() * 1000)
    results = detector.detect_for_video(mp_image, timestamp)

    total_open_fingers = -1  # Default value when no hand is on screen

    # Check if a hand is captured
    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            opened_fingers = []

            # --- CHECK 4 STANDARD FINGERS (Index, Middle, Ring, Pinky) ---
            finger_tips = [8, 12, 16, 20]
            finger_pips = [6, 10, 14, 18]

            for i in range(4):
                tip = hand_landmarks[finger_tips[i]]
                pip = hand_landmarks[finger_pips[i]]
                
                # Y decreases as you move up the screen. Tip Y < Joint Y means finger is UP.
                if tip.y < pip.y:
                    opened_fingers.append(True)
                else:
                    opened_fingers.append(False)

            # --- CHECK THE THUMB ---
            thumb_tip = hand_landmarks[4]
            thumb_ip = hand_landmarks[3]
            
            if abs(thumb_tip.x - hand_landmarks[0].x) > abs(thumb_ip.x - hand_landmarks[0].x):
                opened_fingers.append(True)
            else:
                opened_fingers.append(False)

            # Count total fingers that returned True
            total_open_fingers = opened_fingers.count(True)

            # --- 🛠️ NEW: DRAW GREEN TARGETS AND LABELS ON YOUR PHYSICAL HAND ---
            fingertip_ids = [4, 8, 12, 16, 20] 
            labels = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

            for idx, tip_id in enumerate(fingertip_ids):
                landmark = hand_landmarks[tip_id]
                
                # Convert normalized tracking coordinates (0.0 to 1.0) to screen space pixels
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                
                # Draw a vibrant green filled target circle over your real fingertip
                cv2.circle(frame, (cx, cy), 10, (0, 255, 0), cv2.FILLED)
                
                # Overlay the label string ("ID X: Name") right next to each dot
                cv2.putText(frame, f"ID {tip_id}: {labels[idx]}", (cx + 15, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

    # 5. Audio Control & HUD Text Logic
    status_text = "No Hand Detected"
    text_color = (255, 255, 255)

    if total_open_fingers == 5:
        status_text = "Gesture: OPEN HAND"
        text_color = (0, 255, 0) # Green text
        if not is_playing:
            pygame.mixer.music.play(-1)  # Loop track
            is_playing = True
            print("🎵 Open hand detected! Music Playing!")
            
    elif total_open_fingers == 0:
        status_text = "Gesture: FIST"
        text_color = (0, 0, 255) # Red text
        if is_playing:
            pygame.mixer.music.stop()
            is_playing = False
            print("⏸️ Fist detected! Music Paused.")
            
    elif total_open_fingers > 0:
        status_text = f"Fingers Open: {total_open_fingers}"
        text_color = (255, 255, 0) # Yellow text

    # Overlay global framework information onto the camera window (HUD)
    cv2.putText(frame, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2, cv2.LINE_AA)
    
    # Show video feed window
    cv2.imshow("Hand Music Controller", frame)

    # Quit on hitting 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup system profiles
cap.release()
cv2.destroyAllWindows()
detector.close()
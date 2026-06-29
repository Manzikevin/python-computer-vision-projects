import cv2
import mediapipe as mp
import numpy as np

# Clear and robust initialization via the top-level tasks module
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

# 1. Initialize Modern MediaPipe Tasks API Face Landmarker
base_options = BaseOptions(model_asset_path='face_landmarker.task')
options = FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)
detector = FaceLandmarker.create_from_options(options)

overlay_img = cv2.imread('sunglasses.png', cv2.IMREAD_UNCHANGED)
EAR_THRESHOLD = 0.22   
CONSEC_FRAMES = 15     
BLINK_COUNTER = 0

cap = cv2.VideoCapture(0)

def calculate_ear(landmarks, eye_points, img_w, img_h):
    coords = []
    for point in eye_points:
        lm = landmarks[point]
        coords.append((int(lm.x * img_w), int(lm.y * img_h)))
    v1 = np.linalg.norm(np.array(coords[1]) - np.array(coords[5]))
    v2 = np.linalg.norm(np.array(coords[4]) - np.array(coords[2])) 
    h = np.linalg.norm(np.array(coords[0]) - np.array(coords[3]))
    return (v1 + v2) / (2.0 * h)

def overlay_transparent(background, overlay, x, y, overlay_w, overlay_h):
    overlay_resized = cv2.resize(overlay, (overlay_w, overlay_h))
    alpha = overlay_resized[:, :, 3] / 255.0
    alpha_inv = 1.0 - alpha
    for c in range(0, 3):
        background[y:y+overlay_h, x:x+overlay_w, c] = (
            alpha * overlay_resized[:, :, c] + alpha_inv * background[y:y+overlay_h, x:x+overlay_w, c]
        )
    return background

while cap.isOpened():
    success, frame = cap.read()
    if not success: continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    # Process using the mp.Image object format
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = detector.detect(mp_image)
    
    if results.face_landmarks:
        for landmarks in results.face_landmarks:
            left_eye_indices = [362, 385, 387, 263, 373, 380]
            right_eye_indices = [33, 160, 158, 133, 153, 144]
            
            left_ear = calculate_ear(landmarks, left_eye_indices, w, h)
            right_ear = calculate_ear(landmarks, right_eye_indices, w, h)
            avg_ear = (left_ear + right_ear) / 2.0
            
            if avg_ear < EAR_THRESHOLD:
                BLINK_COUNTER += 1
                if BLINK_COUNTER >= CONSEC_FRAMES:
                    cv2.putText(frame, "DROWSINESS ALERT!", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            else:
                BLINK_COUNTER = 0
                
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if overlay_img is not None:
                right_temple = (int(landmarks[130].x * w), int(landmarks[130].y * h))
                left_temple = (int(landmarks[359].x * w), int(landmarks[359].y * h))
                nose_bridge = (int(landmarks[6].x * w), int(landmarks[6].y * h))
                
                glasses_w = int(np.linalg.norm(np.array(right_temple) - np.array(left_temple)) * 1.15)
                glasses_h = int(glasses_w * (overlay_img.shape[0] / overlay_img.shape[1]))
                
                glass_x = int(nose_bridge[0] - (glasses_w / 2))
                glass_y = int(nose_bridge[1] - (glasses_h / 2))
                
                if glass_x > 0 and glass_y > 0 and (glass_x + glasses_w) < w and (glass_y + glasses_h) < h:
                    frame = overlay_transparent(frame, overlay_img, glass_x, glass_y, glasses_w, glasses_h)

    cv2.imshow('Virtual Glasses & Drowsiness Tracker', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
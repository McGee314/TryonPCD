"""
Quick demo - Webcam dengan Haar Cascade dan mata anime custom
"""
import cv2
import numpy as np
from pathlib import Path

# Load Haar Cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Load anime eyes
left_eye_img = cv2.imread('assets/mata_anime.png', cv2.IMREAD_UNCHANGED)
right_eye_img = cv2.imread('assets/mata_anime.png', cv2.IMREAD_UNCHANGED)

print("✅ Cascades loaded")
print(f"✅ Anime eyes loaded: {left_eye_img.shape if left_eye_img is not None else 'FAILED'}")

def overlay_image(background, overlay, x, y):
    """Simple alpha blending"""
    if overlay is None:
        return background
    
    h, w = overlay.shape[:2]
    
    # Bounds check
    if y + h > background.shape[0] or x + w > background.shape[1] or x < 0 or y < 0:
        return background
    
    # Get alpha channel
    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0
        overlay_rgb = overlay[:, :, :3]
    else:
        alpha = np.ones((h, w))
        overlay_rgb = overlay
    
    # Blend
    for c in range(3):
        background[y:y+h, x:x+w, c] = (
            alpha * overlay_rgb[:, :, c] + 
            (1 - alpha) * background[y:y+h, x:x+w, c]
        )
    
    return background

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot open webcam!")
    exit()

print("\n🎥 Webcam started!")
print("Controls:")
print("  - Press 'q' to quit")
print("  - Press '+' to increase eye size")
print("  - Press '-' to decrease eye size")

eye_scale = 1.2
frame_count = 0

cv2.namedWindow('Anime Eye Try-On', cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    
    for (x, y, w, h) in faces:
        # Draw face rectangle (optional - comment out if you don't want it)
        # cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # ROI for eyes (upper half of face)
        roi_gray = gray[y:y+int(h*0.6), x:x+w]
        roi_color = frame[y:y+int(h*0.6), x:x+w]
        
        # Detect eyes
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 5, minSize=(20, 20))
        
        if len(eyes) >= 2:
            # Sort eyes by x position (left to right)
            eyes = sorted(eyes, key=lambda e: e[0])
            
            # Use first two eyes
            for i, (ex, ey, ew, eh) in enumerate(eyes[:2]):
                # Calculate position
                eye_x = x + ex
                eye_y = y + ey
                
                # Resize anime eye
                anime_eye = left_eye_img if i == 0 else right_eye_img
                
                if anime_eye is not None:
                    new_size = int(ew * eye_scale)
                    anime_resized = cv2.resize(anime_eye, (new_size, new_size))
                    
                    # Center position
                    overlay_x = eye_x + (ew - new_size) // 2
                    overlay_y = eye_y + (eh - new_size) // 2
                    
                    # Overlay
                    frame = overlay_image(frame, anime_resized, overlay_x, overlay_y)
    
    # Show FPS
    cv2.putText(frame, f"FPS: ~30 | Frame: {frame_count}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Eye Scale: {eye_scale:.1f}x", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "Press 'q' to quit", (10, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    cv2.imshow('Anime Eye Try-On', frame)
    
    # Handle keys
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('+') or key == ord('='):
        eye_scale = min(3.0, eye_scale + 0.1)
        print(f"Eye scale: {eye_scale:.1f}x")
    elif key == ord('-') or key == ord('_'):
        eye_scale = max(0.5, eye_scale - 0.1)
        print(f"Eye scale: {eye_scale:.1f}x")

cap.release()
cv2.destroyAllWindows()
print(f"\n✅ Session completed! Total frames: {frame_count}")

"""
Simple webcam test script
"""
import cv2
import sys

print("Testing webcam access...")
print(f"OpenCV version: {cv2.__version__}")

# Try to open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ ERROR: Cannot open webcam!")
    print("\nPossible solutions:")
    print("1. Check if another app is using the camera")
    print("2. Give Terminal permission to access camera:")
    print("   System Preferences → Security & Privacy → Camera → Allow Terminal")
    sys.exit(1)

print("✅ Webcam opened successfully!")
print(f"   Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
print(f"   FPS: {cap.get(cv2.CAP_PROP_FPS)}")

print("\nReading frame...")
ret, frame = cap.read()

if ret:
    print("✅ Frame captured successfully!")
    print(f"   Frame shape: {frame.shape}")
    
    # Try to display
    print("\nAttempting to show window...")
    print("Press 'q' to quit")
    
    cv2.namedWindow('Webcam Test', cv2.WINDOW_NORMAL)
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        frame_count += 1
        
        # Add text
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Webcam Test', frame)
        
        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print(f"\n✅ Test completed! Captured {frame_count} frames")
            break
else:
    print("❌ ERROR: Cannot read frame from webcam!")

cap.release()
cv2.destroyAllWindows()
print("\nWebcam test finished.")

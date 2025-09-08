import cv2
import os

# Create folder if not exists
SAVE_FOLDER = "gesture_templates"
os.makedirs(SAVE_FOLDER, exist_ok=True)

# ROI box
x, y, w, h = 300, 100, 300, 300

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("❌ Could not open webcam.")
    exit()

print("🎥 Press A-Z to save gesture, Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    frame = cv2.flip(frame, 1)
    roi = frame[y:y+h, x:x+w]
    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.putText(frame, "Press A-Z to save gesture | Q to quit", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Capture Gesture", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif 65 <= key <= 90:  # A-Z
        letter = chr(key)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        save_path = os.path.join(SAVE_FOLDER, f"{letter}.jpg")
        success = cv2.imwrite(save_path, gray_roi)
        if success:
            print(f"✅ Saved: {save_path}")
        else:
            print(f"❌ Failed to save: {save_path}")

cap.release()
cv2.destroyAllWindows()

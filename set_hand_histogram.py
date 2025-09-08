import cv2
import numpy as np
import pyttsx3
import os
from threading import Thread

# Initialize Text-to-Speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Load gesture templates from folder
TEMPLATES = {}
TEMPLATE_FOLDER = 'gesture_templates'
for filename in os.listdir(TEMPLATE_FOLDER):
    if filename.lower().endswith('.jpg'):
        label = os.path.splitext(filename)[0].upper()
        path = os.path.join(TEMPLATE_FOLDER, filename)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            TEMPLATES[label] = img
        else:
            print(f"⚠️ Could not load image: {filename}")

# Match the input image with templates
def match_template(hand_img):
    best_match = ""
    highest_score = 0
    for label, template in TEMPLATES.items():
        try:
            resized = cv2.resize(hand_img, template.shape[::-1])
            result = cv2.matchTemplate(resized, template, cv2.TM_CCOEFF_NORMED)
            score = result[0][0]
            if score > highest_score:
                highest_score = score
                best_match = label
        except Exception as e:
            print(f"Template matching error with {label}: {e}")
            continue
    return best_match if highest_score > 0.35 else ""

# Main recognition function
def recognize():
    cam = None
    for index in range(3):  # Try different camera indices
        temp_cam = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if temp_cam.isOpened():
            cam = temp_cam
            break

    if not cam or not cam.isOpened():
        print("❌ Webcam not found.")
        return

    x, y, w, h = 300, 100, 300, 300
    prev_prediction = ""
    count = 0
    sentence = ""

    while True:
        ret, img = cam.read()
        if not ret:
            print("❌ Failed to grab frame.")
            break

        img = cv2.flip(img, 1)
        roi = img[y:y+h, x:x+w]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        prediction = ""

        if contours:
            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) > 10000:
                x1, y1, w1, h1 = cv2.boundingRect(contour)
                hand_img = thresh[y1:y1+h1, x1:x1+w1]
                prediction = match_template(hand_img)

        if prediction == prev_prediction:
            count += 1
        else:
            count = 0
            prev_prediction = prediction

        if count > 15 and prediction:
            sentence += prediction
            Thread(target=engine.say, args=(prediction,)).start()
            count = 0

        blackboard = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(blackboard, f"Prediction: {prediction}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(blackboard, f"Sentence: {sentence}", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        stacked = np.hstack((img, blackboard))
        cv2.imshow("ASL Recognition", stacked)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            sentence = ""

    cam.release()
    cv2.destroyAllWindows()

# Run the recognizer
if __name__ == "__main__":
    recognize()

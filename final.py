import cv2
import numpy as np
import os

# Load gesture templates
TEMPLATE_FOLDER = 'gesture_templates'
TEMPLATES = {}
for file in os.listdir(TEMPLATE_FOLDER):
    if file.endswith('.jpg'):
        label = os.path.splitext(file)[0].upper()
        path = os.path.join(TEMPLATE_FOLDER, file)
        TEMPLATES[label] = cv2.imread(path, 0)

# Match a hand gesture with templates
def match_template(roi):
    best_score = 0
    best_label = ""
    for label, template in TEMPLATES.items():
        try:
            roi_resized = cv2.resize(roi, template.shape[::-1])
            result = cv2.matchTemplate(roi_resized, template, cv2.TM_CCOEFF_NORMED)
            score = result[0][0]
            if score > best_score:
                best_score = score
                best_label = label
        except:
            continue
    return best_label if best_score > 0.4 else ""

# Recognition loop
def recognize():
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        print("❌ Could not open webcam.")
        return

    _, sample_frame = cam.read()
    frame_height, frame_width = sample_frame.shape[:2]

    roi_w, roi_h = 400, 400
    center_x, center_y = frame_width // 2, frame_height // 2
    x = center_x - roi_w // 2
    y = center_y - roi_h // 2

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(frame.shape[1], x + roi_w), min(frame.shape[0], y + roi_h)

        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        prediction = ""
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(max_contour) > 10000:
                x3, y3, w3, h3 = cv2.boundingRect(max_contour)
                hand_img = thresh[y3:y3+h3, x3:x3+w3]
                prediction = match_template(hand_img)

        # Display prediction on ROI window
        roi_color_resized = cv2.resize(roi, (320, 320))
        if prediction:
            cv2.putText(roi_color_resized, f'Sign: {prediction}', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Color ROI", roi_color_resized)
        cv2.moveWindow("Color ROI", 400, 100)

        thresh_resized = cv2.resize(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR), (320, 320))
        cv2.imshow("Threshold ROI", thresh_resized)
        cv2.moveWindow("Threshold ROI", 750, 100)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognize()

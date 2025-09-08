# text_to_sign.py
import os
import cv2

def play_sign_video(text, folder='sign_videos'):
    for word in text.upper().split():
        path = os.path.join(folder, f'{word}.mp4')
        if os.path.exists(path):
            cap = cv2.VideoCapture(path)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.imshow("Sign Video", frame)
                if cv2.waitKey(30) & 0xFF == ord('q'):
                    break
            cap.release()
    cv2.destroyAllWindows()

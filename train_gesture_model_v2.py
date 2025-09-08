# train_gesture_model_v2.py
import os
import cv2
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

def get_data(data_dir='gestures'):
    data = []
    labels = []
    for label in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, label)
        if not os.path.isdir(folder_path):
            continue
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (50, 50))
                data.append(img.flatten())
                labels.append(int(label))
    return np.array(data), np.array(labels)

X, y = get_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, verbose=True)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

joblib.dump(clf, 'gesture_model.pkl')
print("✅ gesture_model.pkl saved successfully.")

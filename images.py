import os

TEMPLATE_FOLDER = "gesture_templates"

print("Looking for gesture images in:", TEMPLATE_FOLDER)

for filename in os.listdir(TEMPLATE_FOLDER):
    if filename.endswith(".jpg"):
        path = os.path.join(TEMPLATE_FOLDER, filename)
        print("✅ Found image:", path)

import os
import cv2

# Folder where gesture images are stored
TEMPLATE_FOLDER = "gesture_templates"

# Desired size for all templates
TARGET_SIZE = (50, 50)

# Loop through each file in the folder
for filename in os.listdir(TEMPLATE_FOLDER):
    if filename.lower().endswith(".jpg"):
        filepath = os.path.join(TEMPLATE_FOLDER, filename)

        # Load image using OpenCV
        img = cv2.imread(filepath)
        if img is None:
            print(f"❌ Could not load {filename}")
            continue

        # Resize to 50x50
        img_resized = cv2.resize(img, TARGET_SIZE)

        # Extract base letter from filename (e.g., A_test → A)
        letter = filename[0].upper()
        new_filename = f"{letter}.jpg"
        new_filepath = os.path.join(TEMPLATE_FOLDER, new_filename)

        # Save resized image with new name
        cv2.imwrite(new_filepath, img_resized)
        print(f"✅ {filename} → {new_filename} (resized to {TARGET_SIZE})")

print("🎉 All gesture templates renamed and resized!")

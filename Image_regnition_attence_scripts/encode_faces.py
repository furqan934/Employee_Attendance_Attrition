import os
import pickle
from PIL import Image
import numpy as np
import face_recognition

# Paths
DATASET_PATH = "datasets/face_dataset"
ENCODINGS_FILE = "models/face_encodings.pkl"

# Lists to store encodings and names
known_encodings = []
known_names = []

print(" Starting face encoding...\n")

# Loop over each employee folder
for employee_name in os.listdir(DATASET_PATH):
    employee_folder = os.path.join(DATASET_PATH, employee_name)
    if not os.path.isdir(employee_folder):
        continue

    print(f"Processing employee: {employee_name}")

    # Loop over each image in the employee folder
    for image_name in os.listdir(employee_folder):
        image_path = os.path.join(employee_folder, image_name)
        print(f"  Loading image: {image_path}")

        try:
            # Open with PIL and convert to RGB (8-bit)
             pil_image = Image.open(image_path).convert("RGB")
             # Convert to numpy array with dtype uint8
             image = np.array(pil_image, dtype=np.uint8)

        except Exception as e:
            print(f"  Failed to load image: {e}")
            continue

        # Detect faces
        face_locations = face_recognition.face_locations(image, model="hog")
        if len(face_locations) == 0:
            print("   No face detected")
            continue

        # Encode faces
        encodings = face_recognition.face_encodings(image, face_locations)
        for encoding in encodings:
            known_encodings.append(encoding)
            known_names.append(employee_name)

# Save encodings
os.makedirs("models", exist_ok=True)
with open(ENCODINGS_FILE, "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print(f"\n Total faces encoded: {len(known_encodings)}")
print("💾 Face encodings saved successfully!")

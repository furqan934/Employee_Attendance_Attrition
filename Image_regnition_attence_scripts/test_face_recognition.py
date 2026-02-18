import pickle
import face_recognition
from PIL import Image
import numpy as np
import os

# Paths
ENCODINGS_FILE = "models/face_encodings.pkl"
TEST_IMAGES_FOLDER = "datasets/test_images"

# Load known encodings
with open(ENCODINGS_FILE, "rb") as f:
    known_encodings, known_names = pickle.load(f)

# Loop over all test images
for test_image_name in os.listdir(TEST_IMAGES_FOLDER):
    if not test_image_name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    test_image_path = os.path.join(TEST_IMAGES_FOLDER, test_image_name)
    print(f"Processing: {test_image_name}")

    # Load image
    image = Image.open(test_image_path).convert("RGB")
    image = np.asarray(image, dtype=np.uint8)

    # Detect faces
    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)

    if len(face_encodings) == 0:
        print("No face detected in this image\n")
        continue

    # Compare faces
    for encoding in face_encodings:
        matches = face_recognition.compare_faces(
            known_encodings, encoding, tolerance=0.5
        )

        name = "Unknown"
        if True in matches:
            index = matches.index(True)
            name = known_names[index]
        print(f"Recognized: {name}\n")

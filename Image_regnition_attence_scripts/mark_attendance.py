import pickle
import face_recognition
from PIL import Image
import numpy as np
import csv
from datetime import datetime
import os

ENCODINGS_FILE = "models/face_encodings.pkl"
TEST_IMAGES_DIR = "datasets/test_images"
ATTENDANCE_FILE = "attendance.csv"

# Load known face encodings
with open(ENCODINGS_FILE, "rb") as f:
    known_encodings, known_names = pickle.load(f)

# Loop over all test images
for img_name in os.listdir(TEST_IMAGES_DIR):

    if not img_name.lower().endswith(".jpg"):
        continue

    img_path = os.path.join(TEST_IMAGES_DIR, img_name)
    print(f"\nProcessing {img_name}")

    image = Image.open(img_path).convert("RGB")
    image = np.asarray(image)

    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)

    if len(face_encodings) == 0:
        print("No face detected")
        continue

    name = "Unknown"

    for encoding in face_encodings:
        matches = face_recognition.compare_faces(
            known_encodings, encoding, tolerance=0.5
        )
        if True in matches:
            name = known_names[matches.index(True)]

    if name == "Unknown":
        print("Face not recognized")
        continue

    # Attendance info
    today = datetime.now().strftime("%Y-%m-%d")
    time_now = datetime.now().strftime("%H:%M:%S")

    already_marked = False
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if row and row[0] == name and row[1] == today:
                    already_marked = True
                    break

    if already_marked:
        print(f"Attendance already marked for {name}")
    else:
        with open(ATTENDANCE_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, today, time_now])
        print(f"Attendance marked for {name}")



"""
PHASE 3: Predict Attrition From Face Image (OPTION 1)

Face → Employee → HR Data → ML Model → Prediction
"""

import pickle
import pandas as pd
import numpy as np
from PIL import Image
import face_recognition

# PATHS
# ==================================

MODEL_PATH = "models/attrition_model.pkl"
HR_DATA_PATH = "datasets/employee_data.csv"
KNOWN_FACE_PATH = "models/face_encodings.pkl"
TEST_IMAGE_PATH = "datasets/test_images/test_face_1.jpg"
ENCODER_PATH = "models/label_encoders.pkl"
FEATURE_PATH = "models/feature_columns.pkl"




# LOAD MODEL & FACE DATA

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(ENCODER_PATH, "rb") as f:
    label_encoders = pickle.load(f)


with open(KNOWN_FACE_PATH, "rb") as f:
    known_encodings, known_names = pickle.load(f)
with open(FEATURE_PATH, "rb") as f:
    feature_columns = pickle.load(f)

print(" Model & face data loaded")

# ==================================
# STEP 1: FACE RECOGNITION
# =================================

image = Image.open(TEST_IMAGE_PATH).convert("RGB")
image_np = np.array(image)

face_locations = face_recognition.face_locations(image_np)
face_encodings = face_recognition.face_encodings(image_np, face_locations)

if len(face_encodings) == 0:
    print(" No face detected")
    exit()

test_encoding = face_encodings[0]

matches = face_recognition.compare_faces(known_encodings, test_encoding)

if True not in matches:
    print(" Face not recognized")
    exit()

match_index = matches.index(True)
employee_name = known_names[match_index]

# Convert employee1 → 1
employee_number = int(employee_name.replace("employee", ""))

print(f"👤 Employee Identified: {employee_name}")


# ==================================
# STEP 2: LOAD HR DATA
# ==================================

df = pd.read_csv(HR_DATA_PATH)

employee_row = df[df["EmployeeNumber"] == employee_number].copy()

if employee_row.empty:
    print(" HR record not found")
    exit()
# ==================================
# STEP 3: SAME PREPROCESSING AS TRAINING
# =================================

# Drop unused columns
drop_columns = ["EmployeeCount", "Over18", "StandardHours"]
employee_row.drop(columns=drop_columns, inplace=True)

# Encode categorical columns
for col, encoder in label_encoders.items():
    if col in employee_row.columns:
        employee_row[col] = encoder.transform(employee_row[col])

# Prepare input features
# X = employee_row.drop("Attrition", axis=1) 
# Prepare input features in SAME ORDER as training
X = employee_row[feature_columns]

# Safety check
if X.shape[0] == 0:
    print(" No valid data for prediction")
    exit()


# ==================================
# STEP 4: ATTRITION PREDICTION
# ==================================

prediction = model.predict(X)[0]
probability = model.predict_proba(X)[0][1]

result = "YES (High Risk)" if prediction == 1 else "NO (Low Risk)"

print("\n📊 ATTRITION PREDICTION RESULT")
print("--------------------------------")
print(f"Employee ID : {employee_name}")
print(f"Attrition   : {result}")
print(f"Risk Score  : {probability:.2f}")

print("\n🎉 SYSTEM WORKING SUCCESSFULLY!")

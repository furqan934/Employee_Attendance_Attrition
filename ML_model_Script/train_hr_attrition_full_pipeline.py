"""
Employee Attrition Prediction - Full ML Pipeline

This script performs:
1. Load HR dataset
2. Data cleaning
3. Categorical encoding
4. Train-test split
5. Model training (RandomForest)
6. Evaluation
7. Model saving

Project: AI-based Employee Attendance & Attrition System
"""

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# STEP 1: LOAD DATASET

DATASET_PATH = "datasets/employee_data.csv"
MODEL_PATH = "models/attrition_model.pkl"

print(" Loading HR dataset...")
df = pd.read_csv(DATASET_PATH)
print(f"Dataset shape: {df.shape}")


# STEP 2: DATA CLEANING

# Drop constant / useless columns
drop_columns = ["EmployeeCount", "Over18", "StandardHours"]
df.drop(columns=drop_columns, inplace=True)

# Convert target variable to binary
df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

print(" Data cleaning completed")


# STEP 3: ENCODE CATEGORICAL FEATURES

label_encoders = {}

categorical_cols = df.select_dtypes(include=["object"]).columns

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le



# STEP 4: FEATURE / TARGET SPLIT

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# SAVE FEATURE COLUMNS (IMPORTANT FOR PREDICTION)
FEATURE_PATH = "models/feature_columns.pkl"

with open(FEATURE_PATH, "wb") as f:
    pickle.dump(X.columns.tolist(), f)

print(" Feature columns saved")


print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")



# STEP 5: TRAIN / TEST SPLIT


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(" Train-test split completed")



# STEP 6: MODEL TRAINING

print(" Training RandomForest model...")

model = RandomForestClassifier(
    n_estimators=300,     # More trees = better learning
    max_depth=12,         # Prevent overfitting
    min_samples_split=10,
    random_state=42,
    n_jobs=-1             # Use all CPU cores
)

model.fit(X_train, y_train)

print(" Model training completed")


# STEP 7: MODEL EVALUATION


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n MODEL PERFORMANCE")
print("-----------------------")
print(f"Accuracy: {accuracy:.4f}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# STEP 8: SAVE TRAINED MODEL

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

with open("models/label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

print("\n Trained model saved successfully")
print(f"Model path: {MODEL_PATH}")

print("\n HR Attrition ML Pipeline Completed Successfully!")

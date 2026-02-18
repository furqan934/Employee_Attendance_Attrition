import streamlit as st
import pickle
import pandas as pd
import numpy as np
import cv2
import face_recognition
from datetime import datetime


# PAGE CONFIG
# -----------------------------------------
st.set_page_config(
    page_title="AI Employee Attrition System",
    page_icon="🧠",
    layout="wide"
)

# SIDEBAR
# -----------------------------------------
st.sidebar.title("📌 Navigation")
menu = st.sidebar.radio(
    "Select View",
    ["🔍 Employee Scan", "📊 Attendance Records", "ℹ️ About System"]
)

# -----------------------------------------
# LOAD MODELS & DATA
# -----------------------------------------
@st.cache_resource
def load_models():
    with open("models/attrition_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("models/face_encodings.pkl", "rb") as f:
        known_encodings, known_names = pickle.load(f)

    with open("models/label_encoders.pkl", "rb") as f:
        label_encoders = pickle.load(f)

    hr_df = pd.read_csv("datasets/employee_data.csv")

    return model, known_encodings, known_names, label_encoders, hr_df


model, known_encodings, known_names, label_encoders, hr_df = load_models()

attendance_file = "attendance.csv"

# =========================================================
# 🔍 EMPLOYEE SCAN
# =========================================================
if menu == "🔍 Employee Scan":

    st.title("🧠 AI Employee Attrition Prediction System")
    st.caption("Real-time Face Recognition + Attendance + HR Analytics")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📸 Capture / Upload Image")
        option = st.radio("Image Source", ["Camera", "Upload Image"])

        image = None

        if option == "Camera":
            camera_image = st.camera_input("Take a picture")
            if camera_image:
                image = cv2.imdecode(
                    np.frombuffer(camera_image.getvalue(), np.uint8),
                    cv2.IMREAD_COLOR
                )
        else:
            uploaded_file = st.file_uploader("Upload Image", ["jpg", "png", "jpeg"])
            if uploaded_file:
                image = cv2.imdecode(
                    np.frombuffer(uploaded_file.read(), np.uint8),
                    cv2.IMREAD_COLOR
                )

    if image is not None:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_image)
        face_encodings = face_recognition.face_encodings(rgb_image, face_locations)

        if not face_encodings:
            st.error("❌ No face detected")
            st.stop()

        test_encoding = face_encodings[0]
        matches = face_recognition.compare_faces(known_encodings, test_encoding)

        if True not in matches:
            st.error("❌ Face not recognized (Not a registered employee)")
            st.stop()

        match_index = matches.index(True)
        employee_name = known_names[match_index]
        employee_number = int(employee_name.replace("employee", ""))

        with col2:
            st.subheader("👤 Employee Identified")
            st.success(employee_name)

        # -----------------------------------------
        # ATTENDANCE
        # -----------------------------------------
        today = datetime.now().strftime("%Y-%m-%d")
        current_time = datetime.now().strftime("%H:%M:%S")

        try:
            attendance_df = pd.read_csv(attendance_file)
        except FileNotFoundError:
            attendance_df = pd.DataFrame(columns=["Name", "Date", "Time"])

        already_marked = (
            (attendance_df["Name"] == employee_name) &
            (attendance_df["Date"] == today)
        ).any()

        if not already_marked:
            new_entry = pd.DataFrame(
                [[employee_name, today, current_time]],
                columns=["Name", "Date", "Time"]
            )
            attendance_df = pd.concat([attendance_df, new_entry], ignore_index=True)
            attendance_df.to_csv(attendance_file, index=False)
            st.success("✅ Attendance marked successfully")
        else:
            st.info("ℹ️ Attendance already marked today")

        # -----------------------------------------
        # FETCH HR DATA
        # -----------------------------------------
        employee_row = hr_df[hr_df["EmployeeNumber"] == employee_number]

        drop_columns = ["EmployeeCount", "Over18", "StandardHours"]
        employee_row = employee_row.drop(columns=drop_columns)

        employee_row["Attrition"] = employee_row["Attrition"].map({"Yes": 1, "No": 0})
        X = employee_row.drop("Attrition", axis=1)

        for col, encoder in label_encoders.items():
            if col in X.columns:
                X[col] = encoder.transform(X[col])

        # -----------------------------------------
        # PREDICTION
        # -----------------------------------------
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]

        st.markdown("---")
        st.subheader("📊 Attrition Risk Analysis")

        st.progress(probability)

        if prediction == 1:
            st.error(f"⚠️ High Attrition Risk ({probability:.2f})")
            st.warning(
                "💡 **HR Suggestion:** Consider employee engagement, salary review, "
                "workload balancing, and career growth discussions."
            )
        else:
            st.success(f"✅ Low Attrition Risk ({probability:.2f})")
            st.info("💡 Employee is stable. Maintain motivation & growth opportunities.")

        st.subheader("📋 Employee HR Profile")
        st.dataframe(employee_row)


# 📊 ATTENDANCE RECORDS

elif menu == "📊 Attendance Records":
    st.title("📊 Attendance Dashboard")

    try:
        attendance_df = pd.read_csv(attendance_file)
        st.dataframe(attendance_df)
        st.download_button(
            "⬇️ Download Attendance CSV",
            attendance_df.to_csv(index=False),
            "attendance.csv",
            "text/csv"
        )
    except FileNotFoundError:
        st.warning("No attendance records found")

#  AB OUT SYSTEM 
else:
    st.title("ℹ️ About This System")
    st.markdown("""
    **AI Employee Attrition System** uses:
    - Face Recognition for employee identification
    - Automated attendance marking
    - Machine Learning for attrition prediction
    - HR analytics for decision support

    🔒 Works only with registered employees  
    📊 Predictions based on HR data  
    🎯 Designed for real-world enterprise use
    """)

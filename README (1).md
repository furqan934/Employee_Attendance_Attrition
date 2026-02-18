
# AI-Based Employee Attendance & Attrition Prediction System

## Project Overview
This project is an Artificial Intelligence–based Employee Attendance and Attrition Prediction System.
It integrates Computer Vision (Face Recognition) and Machine Learning (Random Forest) to automate employee attendance and predict employee attrition risk.

## Problem Statement
Traditional attendance systems rely on manual entry or ID cards, are vulnerable to proxy attendance, and do not provide predictive insights for HR decisions.
This project solves these issues by using face recognition for secure attendance and ML for attrition prediction.

## Objectives
- Automatic employee identification using face recognition
- Contactless and fraud-free attendance marking
- Prediction of employee attrition risk
- Real-time results using Streamlit UI

## Technologies Used
- Python 3
- Streamlit
- Scikit-learn
- face_recognition
- NumPy, Pandas, OpenCV
- VS Code

## Directory Structure
AI_Employee_Attendance_Attrition/
AI_Employee_Attendance_Attrition/
│
├── app.py # Main executable file
├── README.md # Project documentation
├── requirements.txt # Required Python libraries
├── attendance.csv # Attendance records
│
├── models/ # Trained models
│ ├── attrition_model.pkl
│ ├── face_encodings.pkl
│ ├── label_encoders.pkl
│
├── datasets/
│ └── employee_data.csv
│
└── diagrams/ # (Optional) Architecture & DFD diagrams

## How to Run
1. Create virtual environment:
   python -m venv venv
2. Activate environment:
   venv\Scripts\activate
3. Install requirements:
   pip install -r requirements.txt
4. Run app:
   streamlit run app.py

## Workflow
Face Image → Face Recognition → Attendance → HR Data → ML Model → Attrition Prediction

## Limitations
- Works only on trained faces
- Lighting conditions affect accuracy
- Local CSV storage

## Future Enhancements
- Cloud database
- Live camera streaming
- Mobile application

## Academic Information
Course: Artificial Intelligence Lab
Instructor: Dr. Wajeeha Khalil
Semester: Fall 2025
Department: Computer Science

## References
- Kaggle HR Analytics Dataset
- Scikit-learn Documentation
- Streamlit Documentation

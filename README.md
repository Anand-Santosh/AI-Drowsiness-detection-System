# AI Drowsiness Detection System

## 📌 Project Overview
The AI Drowsiness Detection System is a computer vision–based application developed to detect driver drowsiness and yawning in real time using a webcam. The system analyzes facial landmarks to determine eye closure and mouth opening, and triggers an alarm when drowsiness is detected.

This project aims to reduce road accidents caused by driver fatigue by providing an early warning alert system.

---

## 🎯 Objectives
- Detect eye closure using Eye Aspect Ratio (EAR)
- Detect yawning using Mouth Aspect Ratio (MAR)
- Trigger an alarm when drowsiness is detected
- Work in real time using a webcam
- Provide a simple and efficient AI-based safety solution

---

## 🧠 Technologies Used
- Python
- OpenCV
- Dlib
- NumPy
- SciPy
- Computer Vision
- Machine Learning (Facial Landmark Detection)

---

## ⚙️ How It Works
1. Webcam captures live video frames
2. Face is detected using Dlib’s frontal face detector
3. Facial landmarks are extracted
4. Eye Aspect Ratio (EAR) is calculated to detect eye closure
5. Mouth Aspect Ratio (MAR) is calculated to detect yawning
6. If eyes remain closed for a certain time:
   - Alarm sound is triggered
7. Alarm stops automatically when eyes are opened

---

## ▶️ How to Run the Project
1. Activate your environment
2. Navigate to the project directory
3. Run the main file:

```bash
python main.py

Press Q to quit the application.
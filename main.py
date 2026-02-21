import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
import winsound
import os
import pyttsx3
import threading

# ---------------- VOICE ENGINE ----------------
engine = pyttsx3.init()
engine.setProperty("rate", 160)
engine.setProperty("volume", 1.0)

# ---------------- FUNCTIONS ----------------
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[2], mouth[10])
    B = dist.euclidean(mouth[4], mouth[8])
    C = dist.euclidean(mouth[0], mouth[6])
    return (A + B) / (2.0 * C)

def start_alarm():
    sound_path = os.path.join("assets", "alarm.wav")
    winsound.PlaySound(
        sound_path,
        winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP
    )

def stop_alarm():
    winsound.PlaySound(None, winsound.SND_PURGE)

def speak_alert(text):
    def run_voice():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run_voice, daemon=True).start()

# ---------------- CONSTANTS ----------------
EYE_THRESH = 0.25
EYE_FRAMES = 20
MOUTH_THRESH = 0.75

DISTRACTION_THRESH = 20
DISTRACTION_FRAMES = 15

eye_counter = 0
alarm_on = False
voice_on = False
drowsy_count = 0

distract_counter = 0

# ---------------- LOAD MODELS ----------------
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(
    "models/shape_predictor_68_face_landmarks.dat"
)

LEFT_EYE = list(range(42, 48))
RIGHT_EYE = list(range(36, 42))
MOUTH = list(range(48, 68))
NOSE_POINT = 30

# ---------------- WEBCAM ----------------
cap = cv2.VideoCapture(0)
print("[INFO] Drowsiness + Distraction Detection Started")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        shape = predictor(gray, face)
        coords = np.array([[p.x, p.y] for p in shape.parts()])

        leftEAR = eye_aspect_ratio(coords[LEFT_EYE])
        rightEAR = eye_aspect_ratio(coords[RIGHT_EYE])
        ear = (leftEAR + rightEAR) / 2.0
        mar = mouth_aspect_ratio(coords[MOUTH])

        # Draw contours
        cv2.drawContours(frame, [cv2.convexHull(coords[LEFT_EYE])], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(coords[RIGHT_EYE])], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(coords[MOUTH])], -1, (255, 0, 0), 1)

        # ---------------- DROWSINESS ----------------
        if ear < EYE_THRESH:
            eye_counter += 1

            if eye_counter >= EYE_FRAMES:
                cv2.putText(frame, "DROWSINESS ALERT",
                            (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 3)

                if not alarm_on:
                    alarm_on = True
                    start_alarm()
                    drowsy_count += 1

                if not voice_on:
                    voice_on = True
                    speak_alert("Wake up. You are feeling drowsy.")

        else:
            eye_counter = 0
            if alarm_on:
                stop_alarm()
                alarm_on = False
            voice_on = False

        # ---------------- DISTRACTION ----------------
        left_eye_center = np.mean(coords[LEFT_EYE], axis=0)
        right_eye_center = np.mean(coords[RIGHT_EYE], axis=0)
        eye_center_x = int((left_eye_center[0] + right_eye_center[0]) / 2)

        nose_x = coords[NOSE_POINT][0]

        if abs(nose_x - eye_center_x) > DISTRACTION_THRESH:
            distract_counter += 1
            if distract_counter >= DISTRACTION_FRAMES:
                cv2.putText(frame, "DISTRACTION ALERT",
                            (30, 90), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 165, 255), 3)
        else:
            distract_counter = 0

        # ---------------- YAWN ----------------
        if mar > MOUTH_THRESH:
            cv2.putText(frame, "YAWNING DETECTED",
                        (30, 130), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 0), 2)

        # ---------------- DISPLAY ----------------
        cv2.putText(frame, f"Drowsiness Count: {drowsy_count}",
                    (300, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)

        cv2.putText(frame, f"EAR: {ear:.2f}",
                    (300, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)

        cv2.putText(frame, f"MAR: {mar:.2f}",
                    (300, 90), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)

    cv2.imshow("AI Drowsiness Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

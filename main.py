import cv2
import os
import numpy as np
import time

# Create folder to save captured faces
if not os.path.exists("captured_faces"):
    os.makedirs("captured_faces")

# Load Haar cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

# Start webcam
cap = cv2.VideoCapture(0)
photo_id = 0

# Timer settings
save_interval = 1  # seconds
last_saved_time = 0

# Store previously saved faces (as small grayscale arrays)
saved_faces = []

def is_new_face(face_img, saved_faces, threshold=0.6):
    """Compare face_img with saved_faces; return True if new"""
    face_resized = cv2.resize(face_img, (50, 50))
    face_resized = face_resized.flatten() / 255.0  # normalize
    for saved in saved_faces:
        similarity = np.dot(face_resized, saved) / (np.linalg.norm(face_resized) * np.linalg.norm(saved))
        if similarity > threshold:
            return False
    return True

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    # Display number of faces
    cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Detect eyes
        eyes = eye_cascade.detectMultiScale(roi_gray)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)

        # Detect smiles
        smiles = smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.8, minNeighbors=20)
        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(roi_color, (sx, sy), (sx+sw, sy+sh), (255, 255, 0), 2)
            cv2.putText(frame, "Smiling 😄", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # Save face if interval passed and it's a new face
        current_time = time.time()
        if current_time - last_saved_time > save_interval and is_new_face(roi_gray, saved_faces):
            photo_id += 1
            cv2.imwrite(f"captured_faces/face_{photo_id}.jpg", roi_color)
            face_resized = cv2.resize(roi_gray, (50, 50)).flatten() / 255.0
            saved_faces.append(face_resized)
            last_saved_time = current_time

    # Show the frame
    cv2.imshow("Face, Eye, Smile Detector & Smart Auto Capture", frame)

    # Quit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

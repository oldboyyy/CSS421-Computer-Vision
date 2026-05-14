import cv2
import os
from datetime import datetime

output_folder = "face_detection_results"
os.makedirs(output_folder, exist_ok=True)

face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_classifier.empty():
    print("Error: Haar Cascade classifier could not be loaded.")
    exit()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam could not be opened.")
    exit()

print("Webcam started.")
print("Press 's' to save screenshot.")
print("Press 'q' to quit.")

saved_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Failed to read frame from webcam.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_classifier.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    
    for i, (x, y, w, h) in enumerate(faces, start=1):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(
            frame,
            f"Face {i}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.putText(
        frame,
        f"Detected faces: {len(faces)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Face Detection - Webcam", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        saved_count += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"result_{saved_count}_{timestamp}_faces_{len(faces)}.jpg"
        filepath = os.path.join(output_folder, filename)
        cv2.imwrite(filepath, frame)
        print(f"Saved: {filepath}")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Program finished.")
print(f"Total saved screenshots: {saved_count}")
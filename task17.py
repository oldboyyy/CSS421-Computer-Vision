import cv2
import numpy as np

cap = cv2.VideoCapture("39837-424360872_medium.mp4")

subtractor = cv2.createBackgroundSubtractorMOG2(
    history=10,
    varThreshold=100,
    detectShadows=True
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # apply background subtraction
    mask = subtractor.apply(frame)

    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(30)
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
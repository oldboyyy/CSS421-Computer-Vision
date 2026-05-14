# Related topics:

# GUI Features in OpenCV:

# Getting Started with Images
# Getting Started with Videos
# Drawing Functions in OpenCV
# Tasks:

# Write a program that:

# Starts capturing video from your webcam;
# Shows your name somewhere within the frame;
# Saves a screenshot when you press "s" button on your keyboard;
# Terminates the program when you press "Esc".

import cv2

name = "A D I"

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.putText(
        frame,
        name,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (255, 255, 255),
        3
    )

    cv2.imshow("Webcam", frame)

    key = cv2.waitKey(1)
    if key == ord('s'):
        cv2.imwrite("hello.jpg", frame)
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()

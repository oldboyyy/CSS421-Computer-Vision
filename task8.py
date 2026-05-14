# Related topics:

# Image Processing in OpenCV:

# Image Thresholding
# Smoothing Images
# Morphological Transformations
# Tasks:

# Write a program that opens your camera for video input;
# Apply the following filters:
# Thresholding
# Smoothing
# Morphological transformation
# Display all the four results in the same window (see the example below).

import cv2 as cv
import numpy as np

cap = cv.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

kernel = cv.getStructuringElement(cv.MORPH_RECT, (5, 5))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    _, thresh = cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    smooth = cv.GaussianBlur(frame, (11, 11), 0)
    morph = cv.erode(thresh, kernel, iterations=1)

    thresh_bgr = cv.cvtColor(thresh, cv.COLOR_GRAY2BGR)
    morph_bgr = cv.cvtColor(morph, cv.COLOR_GRAY2BGR)

    h, w = frame.shape[:2]
    thresh_bgr = cv.resize(thresh_bgr, (w, h))
    smooth = cv.resize(smooth, (w, h))
    morph_bgr = cv.resize(morph_bgr, (w, h))

    
    top = np.hstack((frame, thresh_bgr))
    bottom = np.hstack((smooth, morph_bgr))
    grid = np.vstack((top, bottom))

    cv.imshow("Original | Threshold | Smoothing | Morphology", grid) 

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
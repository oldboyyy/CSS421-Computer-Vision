# This is an in-class activity.

# Write a small application to find the Canny edge detection whose threshold values can be varied using two trackbars. This way, you can understand the effect of threshold values.

# Work in pairs - 20 mins
# Submission:
# 1) Program
# 2) Screenshot

import cv2 as cv
import numpy as np

img = cv.imread("adi.jpg")
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

cv.namedWindow("Canny")

def nothing(x):
    pass

cv.createTrackbar("Min Threshold", "Canny", 100, 500, nothing)
cv.createTrackbar("Max Threshold", "Canny", 200, 500, nothing)

while True:
    min_val = cv.getTrackbarPos("Min Threshold", "Canny")
    max_val = cv.getTrackbarPos("Max Threshold", "Canny")

    edges = cv.Canny(gray, min_val, max_val)

    cv.imshow("Canny", edges)

    if cv.waitKey(1) & 0xFF == 27:
        break

cv.destroyAllWindows()

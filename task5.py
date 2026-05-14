# Related topics:

# Image Processing in OpenCV:

# Changing Colorspaces
# Tasks:

# Repeat the object tracking demo with another color (NOT blue).

import cv2 as cv
import numpy as np
cap = cv.VideoCapture(0)
while(True):

    ret, frame = cap.read()
    if not ret:
        break   

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    lower_orange = np.array([10, 100, 100])    
    upper_orange = np.array([20, 255, 255])
    mask = cv.inRange(hsv, lower_orange, upper_orange)
    res = cv.bitwise_and(frame,frame, mask= mask)
    cv.imshow('frame',frame)
    cv.imshow('mask',mask)
    cv.imshow('res',res)
    k = cv.waitKey(5) & 0xFF
    if k == 27:
        break
cv.destroyAllWindows()


# orange = np.uint8([[[0, 165, 255]]])
# hsv_orange = cv.cvtColor(orange,cv.COLOR_BGR2HSV)
# print( hsv_orange )

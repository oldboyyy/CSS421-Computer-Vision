import cv2 as cv
import numpy as np

img = cv.imread("adi.jpg")
assert img is not None, "file could not be read"

display = img.copy()
pts = []

def on_mouse(event, x, y, flags, param):
    global pts, display

    if event == cv.EVENT_LBUTTONDOWN and len(pts) < 4:
        pts.append([x, y])
        cv.circle(display, (x, y), 6, (0, 255, 0), -1)
        cv.imshow("input", display)

        if len(pts) == 4:
            pts1 = np.float32(pts)  # кликай в порядке TL, TR, BL, BR
            w, h = 300, 300
            pts2 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])

            M = cv.getPerspectiveTransform(pts1, pts2)
            dst = cv.warpPerspective(img, M, (w, h))
            cv.imshow("output", dst)

cv.imshow("input", display)
cv.setMouseCallback("input", on_mouse)
cv.waitKey(0)
cv.destroyAllWindows()
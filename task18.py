import cv2 as cv
import numpy as np

cap = cv.VideoCapture(0)

# take first frame
ret, frame = cap.read()
if not ret:
    raise RuntimeError("Cannot read camera")

# ---- manually define ROI by drawing once ----
# draw rectangle around object then press ENTER
r = cv.selectROI("Select Object", frame, False, False)
x, y, w, h = r
track_window = (x, y, w, h)
cv.destroyWindow("Select Object")

# set up ROI for tracking
roi = frame[y:y+h, x:x+w]
hsv_roi = cv.cvtColor(roi, cv.COLOR_BGR2HSV)

mask = cv.inRange(hsv_roi,
                  np.array((0., 60., 32.)),
                  np.array((180., 255., 255.)))

roi_hist = cv.calcHist([hsv_roi], [0], mask, [180], [0, 180])
cv.normalize(roi_hist, roi_hist, 0, 255, cv.NORM_MINMAX)

# termination criteria
term_crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    dst = cv.calcBackProject([hsv], [0], roi_hist, [0, 180], 1)

    # apply camshift
    ret_box, track_window = cv.CamShift(dst, track_window, term_crit)

    # draw rotated rectangle
    pts = cv.boxPoints(ret_box)
    pts = np.int32(pts)

    img2 = cv.polylines(frame, [pts], True, (0, 255, 0), 2)

    cv.imshow("CamShift Tracking", img2)

    k = cv.waitKey(30) & 0xff
    if k == 27:
        break

cap.release()
cv.destroyAllWindows()
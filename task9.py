import cv2 as cv
import numpy as np

cap = cv.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

lower = np.array([58, 0, 66], dtype=np.uint8)
upper = np.array([82, 127, 226], dtype=np.uint8)

kernel = np.ones((5, 5), np.uint8)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    mask = cv.inRange(hsv, lower, upper)
    mask = cv.medianBlur(mask, 5)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, iterations=1)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    best_cnt = None
    best_area = 0.0
    best_box = None

    for cnt in contours:
        area = cv.contourArea(cnt)
        if area < 800:
            continue

        peri = cv.arcLength(cnt, True)
        approx = cv.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) != 4 or not cv.isContourConvex(approx):
            continue

        rect = cv.minAreaRect(cnt)
        box = cv.boxPoints(rect).astype(np.int32)

        if area > best_area:
            best_area = area
            best_cnt = cnt
            best_box = box

    out = frame.copy()

    if best_cnt is not None:
        cv.drawContours(out, [best_box], 0, (0, 255, 0), 2)
        area_px = cv.contourArea(best_cnt)
        x, y, w_bb, h_bb = cv.boundingRect(best_cnt)
        cv.putText(out, f"Area: {area_px:.0f} px^2",
                   (x, max(30, y - 10)), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    res = cv.bitwise_and(frame, frame, mask=mask)

    cv.imshow("frame", out)
    cv.imshow("mask", mask)
    cv.imshow("res", res)

    if (cv.waitKey(5) & 0xFF) == 27:
        break

cap.release()
cv.destroyAllWindows()
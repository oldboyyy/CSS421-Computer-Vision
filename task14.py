import cv2
import numpy as np

img = cv2.imread("example.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_f = np.float32(gray)
dst = cv2.cornerHarris(gray_f, 2, 3, 0.04)
dst = cv2.dilate(dst, None)

harris_img = img.copy()
harris_img[dst > 0.01 * dst.max()] = [0, 0, 255]
cv2.imshow("Harris - Original", harris_img)

sift = cv2.SIFT_create()
kp, des = sift.detectAndCompute(gray, None)
sift_img = cv2.drawKeypoints(img, kp, None)
cv2.imshow("SIFT - Original", sift_img)

corner = img[0:200, 0:200]
zoom = cv2.resize(corner, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
gray_zoom = cv2.cvtColor(zoom, cv2.COLOR_BGR2GRAY)
gray_zoom_f = np.float32(gray_zoom)

dst_zoom = cv2.cornerHarris(gray_zoom_f, 2, 3, 0.04)
dst_zoom = cv2.dilate(dst_zoom, None)

harris_zoom = zoom.copy()
harris_zoom[dst_zoom > 0.01 * dst_zoom.max()] = [0, 0, 255]

cv2.imshow("Harris - Zoom Corner", harris_zoom)
kp_zoom, des_zoom = sift.detectAndCompute(gray_zoom, None)

sift_zoom = cv2.drawKeypoints(zoom, kp_zoom, None)

cv2.imshow("SIFT - Zoom Corner", sift_zoom)

cv2.waitKey(0)
cv2.destroyAllWindows()
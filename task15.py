import cv2
import numpy as np
import time

img = cv2.imread("cube.gif")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create()

start = time.time()
kp_sift, des_sift = sift.detectAndCompute(gray, None)
end = time.time()

sift_img = cv2.drawKeypoints(img, kp_sift, None)

print("sift keypoints:", len(kp_sift))
print("sift time:", end - start)

cv2.imshow("SIFT", sift_img)

orb = cv2.ORB_create()

start = time.time()
kp_orb, des_orb = orb.detectAndCompute(gray, None)
end = time.time()

orb_img = cv2.drawKeypoints(img, kp_orb, None)

print("orb keypoints:", len(kp_orb))
print("orb time:", end - start)

cv2.imshow("ORB", orb_img)

corner = img[0:200, 0:200]

zoom = cv2.resize(corner, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
gray_zoom = cv2.cvtColor(zoom, cv2.COLOR_BGR2GRAY)

kp_sift_z, des_sift_z = sift.detectAndCompute(gray_zoom, None)
sift_zoom = cv2.drawKeypoints(zoom, kp_sift_z, None)

cv2.imshow("sift zoom", sift_zoom)

kp_orb_z, des_orb_z = orb.detectAndCompute(gray_zoom, None)
orb_zoom = cv2.drawKeypoints(zoom, kp_orb_z, None)

cv2.imshow("orb zoom", orb_zoom)

cv2.waitKey(0)
cv2.destroyAllWindows()
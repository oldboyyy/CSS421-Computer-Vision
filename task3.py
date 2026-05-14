# Related topics:

# Core Operations:

# Basic Operations on Images
# Arithmetic Operations on Images
# Tasks:

# Repeat the bitwise operations demo with your own example;
# Put your logo at the bottom-right corner.
# Submission:

# Program (.py file)
# Screenshot (see attached image example).

import cv2 as cv
backImage = cv.imread("mancity.jpg")
logo = cv.imread("bgLogo.jpg")

assert backImage is not None, "file could not be read, check with os.path.exists()"
assert logo is not None, "file could not be read, check with os.path.exists()"

h1, w1 = backImage.shape[:2]

targetwidth = int(w1 * 0.25)
scale = targetwidth / logo.shape[1]

newWidth = int(logo.shape[1] * scale)
newHeight = int(logo.shape[0] * scale)

logo = cv.resize(logo, (newWidth, newHeight), interpolation=cv.INTER_AREA)

h2, w2 = logo.shape[:2]

y1, y2 = h1 - h2, h1
x1, x2 = w1 - w2, w1

roi = backImage[y1:y2, x1:x2]

logoGray = cv.cvtColor(logo, cv.COLOR_BGR2GRAY)
_, mask = cv.threshold(logoGray, 240, 255, cv.THRESH_BINARY_INV)
maskInverse = cv.bitwise_not(mask)


backImage_bg = cv.bitwise_and(roi, roi, mask=maskInverse)
logo_fg = cv.bitwise_and(logo, logo, mask=mask)

dst = cv.add(backImage_bg, logo_fg)
backImage[y1:y2, x1:x2] = dst

cv.imshow("A D 1", backImage)
cv.waitKey(0)
cv.destroyAllWindows()
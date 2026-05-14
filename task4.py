# Related topics:

# Core Operations:

# Basic Operations on Images
# Arithmetic Operations on Images
# Tasks:

# Create a slide show of images in a folder with smooth transition between images using cv.addWeighted function.

import numpy as np  
import cv2 as cv

img1 = cv.imread("/Users/adi/imageFolder/sdu1.jpeg")
img2 = cv.imread("/Users/adi/imageFolder/sdu2.jpeg")
img3 = cv.imread("/Users/adi/imageFolder/sdu3.jpeg")
img4 = cv.imread("/Users/adi/imageFolder/sdu4.jpeg")

assert img1 is not None, "file could not be read, check with os.path.exists()"
assert img2 is not None, "file could not be read, check with os.path.exists()"
assert img3 is not None, "file could not be read, check with os.path.exists()"
assert img4 is not None, "file could not be read, check with os.path.exists()"

images = [img1, img2, img3, img4]

h = images[0].shape[0]
w = images[0].shape[1]

for i in range(len(images)):
    images[i] = cv.resize(images[i], (w, h))

currentImage = 0
for i in range(len(images) - 1):

    currentImage = images[i]
    nextImage = images[i + 1]

    for alpha in np.linspace(0, 1, 100):
        beta = 1 - alpha
        dst = cv.addWeighted(currentImage, beta, nextImage, alpha, 0)

        cv.imshow("A D 1", dst)

        if cv.waitKey(30) & 0xFF == ord('q'):  
            cv.destroyAllWindows()
            exit()
cv.destroyAllWindows()
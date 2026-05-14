import cv2
import numpy as np
import matplotlib.pyplot as plt

IMAGE_PATH = "/Users/adi/downloads/image.jpeg" 

img_bgr = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)
if img_bgr is None:
    assert img_bgr is not None, "file could not be read, check with os.path.exists()"


img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

dark_alpha, dark_beta = 0.6, -40
bright_alpha, bright_beta = 1.4, 30

img_dark = cv2.convertScaleAbs(img, alpha=dark_alpha, beta=dark_beta)
img_bright = cv2.convertScaleAbs(img, alpha=bright_alpha, beta=bright_beta)

img_dark_eq = cv2.equalizeHist(img_dark)
img_bright_eq = cv2.equalizeHist(img_bright)

hist_org = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
hist_dark = cv2.calcHist([img_dark], [0], None, [256], [0, 256]).ravel()
hist_bright = cv2.calcHist([img_bright], [0], None, [256], [0, 256]).ravel()

hist_dark_eq = cv2.calcHist([img_dark_eq], [0], None, [256], [0, 256]).ravel()
hist_bright_eq = cv2.calcHist([img_bright_eq], [0], None, [256], [0, 256]).ravel()

fig1 = plt.figure("Window 1: Original / Darker / Lighter", figsize=(12, 8))

ax = fig1.add_subplot(3, 2, 1)
ax.imshow(img, cmap="gray", vmin=0, vmax=255)
ax.set_title("Original")
ax.axis("off")

ax = fig1.add_subplot(3, 2, 2)
ax.plot(hist_org)
ax.set_xlim([0, 255])
ax.set_title("Original Histogram")

ax = fig1.add_subplot(3, 2, 3)
ax.imshow(img_dark, cmap="gray", vmin=0, vmax=255)
ax.set_title("Darker (low contrast)")
ax.axis("off")

ax = fig1.add_subplot(3, 2, 4)
ax.plot(hist_dark)
ax.set_xlim([0, 255])
ax.set_title("Darker Histogram")

ax = fig1.add_subplot(3, 2, 5)
ax.imshow(img_bright, cmap="gray", vmin=0, vmax=255)
ax.set_title("Lighter (high contrast)")
ax.axis("off")

ax = fig1.add_subplot(3, 2, 6)
ax.plot(hist_bright)
ax.set_xlim([0, 255])
ax.set_title("Lighter Histogram")

fig1.tight_layout()

fig2 = plt.figure("Window 2: Histogram Equalization Results", figsize=(12, 6))

ax = fig2.add_subplot(2, 2, 1)
ax.imshow(img_dark_eq, cmap="gray", vmin=0, vmax=255)
ax.set_title("Equalized (from Dark)")
ax.axis("off")

ax = fig2.add_subplot(2, 2, 2)
ax.plot(hist_dark_eq)
ax.set_xlim([0, 255])
ax.set_title("Histogram (Equalized from Dark)")

ax = fig2.add_subplot(2, 2, 3)
ax.imshow(img_bright_eq, cmap="gray", vmin=0, vmax=255)
ax.set_title("Equalized (from Bright)")
ax.axis("off")

ax = fig2.add_subplot(2, 2, 4)
ax.plot(hist_bright_eq)
ax.set_xlim([0, 255])
ax.set_title("Histogram (Equalized from Bright)")

fig2.tight_layout()

plt.show()
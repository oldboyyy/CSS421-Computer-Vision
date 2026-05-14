# Related topics:

# GUI Features in OpenCV:

# Mouse as a Paint-Brush
# Trackbar as the Color Palette
# Tasks:

# Create a Paint application with adjustable colors and brush radius using trackbars.

# Bonus Task:

# Add an extra trackbar to switch to Eraser mode.
# No extra points, just for fun smile
import cv2 as cv
import numpy as np

drawing = False
color = (0, 0, 0)
brush_size = 5
eraser = 0
def nothing(x):
    pass
def draw(event, x, y, flags, param):
    global drawing, color, brush_size, eraser
    if event == cv.EVENT_LBUTTONDOWN:
        drawing = True
    elif event == cv.EVENT_MOUSEMOVE and drawing:
        if eraser:
            cv.circle(img_draw,(x,y), brush_size, (255,255,255), -1)
        else:
            cv.circle(img_draw, (x , y), brush_size, color, -1)
    elif event == cv.EVENT_LBUTTONUP:
        drawing = False



img_draw = np.ones((1000, 1000, 3), np.uint8)*255
img_color = np.ones((512, 512, 3), np.uint8)*255
cv.namedWindow('draw')
cv.namedWindow('color')
cv.setMouseCallback('draw', draw)
cv.createTrackbar('R', 'color', 0, 255, nothing)
cv.createTrackbar('G', 'color', 0, 255, nothing)
cv.createTrackbar('B', 'color', 0, 255, nothing)
cv.createTrackbar("Brush", "color", 5, 50, nothing)
cv.createTrackbar("Eraser", "color", 0, 1, nothing)

while True:
    r = cv.getTrackbarPos('R', 'color')
    g = cv.getTrackbarPos('G', 'color')
    b = cv.getTrackbarPos('B', 'color')
    brush_size = cv.getTrackbarPos("Brush", "color")
    eraser = cv.getTrackbarPos("Eraser", "color")
    color = (b, g, r)
    img_color[:]= color
    cv.putText(color, f"R: {r}", (10, 25),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv.putText(color, f"G: {g}", (10, 55),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv.putText(color, f"B: {b}", (10, 85),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv.putText(color, f"Brush: {brush_size}", (10, 115),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv.putText(color, f"Eraser: {eraser}", (10, 145),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv.imshow('draw', img_draw)
    cv.imshow('color', img_color)
    key = cv.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key == ord('s'):
        img_draw[:] = 255
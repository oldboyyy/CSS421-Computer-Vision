import cv2
import os

INPUT_VIDEO = "input24task.mp4"
OUTPUT_VIDEO = "detected_output24task.mp4"

if not os.path.exists(INPUT_VIDEO):
    print(f"Error: video file not found: {INPUT_VIDEO}")
    exit()

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    print("Error: could not open input video.")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps == 0:
    fps = 25

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (frame_width, frame_height)
)

background_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=50,
    detectShadows=True
)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    foreground_mask = background_subtractor.apply(frame)

    _, threshold_mask = cv2.threshold(
        foreground_mask,
        250,
        255,
        cv2.THRESH_BINARY
    )

    clean_mask = cv2.morphologyEx(
        threshold_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
    )

    clean_mask = cv2.dilate(
        clean_mask,
        kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        clean_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 1200:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w < 25 or h < 25:
            continue

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Moving Object",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    out.write(frame)

cap.release()
out.release()
cv2.destroyAllWindows()

print("Processing finished.")
print(f"Total frames processed: {frame_count}")
print(f"Output saved as: {OUTPUT_VIDEO}")
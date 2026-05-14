from __future__ import print_function

import numpy as np
import cv2 as cv

PLY_HEADER = '''ply
format ascii 1.0
element vertex %(vert_num)d
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
'''

def save_point_cloud(filename, vertices, rgb_colors):
    vertices = vertices.reshape(-1, 3)
    rgb_colors = rgb_colors.reshape(-1, 3)
    cloud = np.hstack([vertices, rgb_colors])

    with open(filename, 'wb') as file:
        file.write((PLY_HEADER % dict(vert_num=len(cloud))).encode('utf-8'))
        np.savetxt(file, cloud, fmt='%f %f %f %d %d %d ')


def main():
    print("loading images...")

    left_image  = cv.imread("/Users/adi/Desktop/computerVision/tasks/im0.png")
    right_image = cv.imread("/Users/adi/Desktop/computerVision/tasks/im1.png")

    if left_image is None or right_image is None:
        print("Images not found")
        return

    left_image  = cv.pyrDown(left_image)
    right_image = cv.pyrDown(right_image)

    block_window = 5
    disparity_min = 0
    disparity_num = 128

    stereo_matcher = cv.StereoSGBM_create(
        minDisparity=disparity_min,
        numDisparities=disparity_num,
        blockSize=5,
        P1=8 * 3 * block_window ** 2,
        P2=32 * 3 * block_window ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32
    )

    print("computing disparity...")
    disparity = stereo_matcher.compute(left_image, right_image).astype(np.float32) / 16.0

    print("generating 3d point cloud...")
    height, width = left_image.shape[:2]
    focal_length = 0.8 * width

    reprojection_matrix = np.float32([
        [1, 0, 0, -0.5 * width],
        [0, -1, 0, 0.5 * height],
        [0, 0, 0, -focal_length],
        [0, 0, 1, 0]
    ])

    points_3d = cv.reprojectImageTo3D(disparity, reprojection_matrix)
    colors_rgb = cv.cvtColor(left_image, cv.COLOR_BGR2RGB)

    valid_mask = disparity > disparity.min()

    filtered_points = points_3d[valid_mask]
    filtered_colors = colors_rgb[valid_mask]

    output_file = "chess_out.ply"
    save_point_cloud(output_file, filtered_points, filtered_colors)

    print("saved:", output_file)

    cv.imshow("left", left_image)
    cv.imshow("disparity", (disparity - disparity_min) / disparity_num)
    cv.waitKey()


if __name__ == "__main__":
    main()
    cv.destroyAllWindows()
#!/usr/bin/env python
from typing import List
from numpy.typing import ArrayLike
import numpy as np
import cv2  # noqa


known_markers = {
    1: [(-5.75, 5.75), (-1.75, 5.75), (-1.75, 1.75), (-5.75, 1.75)],
    2: [(1.75, -1.75), (5.75, -1.75), (5.75, -5.75), (1.75, -5.75)],
}

im = cv2.imread("test_pic.tiff")

aruco_detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))

detected_markers, ids, _ = aruco_detector.detectMarkers(im)
cv2.aruco.drawDetectedMarkers(im, detected_markers, ids)

print("Detected markers:", ids)
print("Detected corners:", detected_markers)

pixel_points = []
world_points = []

for n in range(len(ids)):
    marker_id = ids[n]
    if marker_id not in known_markers:
        continue
    corners = detected_markers[n][0]        # 4 corners, (x, y) each
    for k in range(4):
        pixel_points.append([corners[k][0], corners[k][1]])
        world_points.append(known_markers[marker_id][k])

H, _ = cv2.findHomography(
    np.array(world_points, dtype=np.float32),
    np.array(pixel_points, dtype=np.float32),
)

origin = cv2.perspectiveTransform(np.array([[[0.0, 0.0]]], dtype=np.float32), H)
origin_x = int(origin[0][0][0])
origin_y = int(origin[0][0][1])

cv2.drawMarker(
    im,
    (origin_x, origin_y), # Center (x, y)
    (0, 0, 255),         # Red (BGR)
    markerType=cv2.MARKER_CROSS,
    markerSize=20,       # Cross size
    thickness=2
)

cv2.imwrite("test_pic_marked.png", im)





def find_hoop_homography(images: ArrayLike, hoop_positions: List[dict]) -> np.ndarray:
    """
    Find homography based on images containing the hoop and the hoop positions loaded from
    the hoop_positions.json file in the following format:

    [{
        "RPY": [-0.0005572332585040621, -3.141058227474627, 0.0005185830258253442],
        "translation_vector": [0.5093259019899434, -0.17564068853313258, 0.04918733225140541]
    },
    {
        "RPY": [-0.0005572332585040621, -3.141058227474627, 0.0005185830258253442],
        "translation_vector": [0.5093569397977782, -0.08814069881074972, 0.04918733225140541]
    },
    ...
    ]
    """

    images = np.asarray(images)
    assert images.shape[0] == len(hoop_positions)
    circles = []
    projected_positions = []

    for image in images:
        prepare_image = cv2.medianBlur(image, 5)
        prepare_image = cv2.cvtColor(prepare_image, cv2.COLOR_BGR2GRAY)

        circle = cv2.HoughCircles(
            prepare_image,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=80,
            param2=50,
            minRadius=100,
            maxRadius=160
        )
        circles.append(circle[0][0][0:2])

    for i in range(len(hoop_positions)):

        T_vector = np.array(hoop_positions[i]["translation_vector"])
        projected_positions.append(T_vector[0:2])
  

    H, _ = cv2.findHomography(np.asarray(circles),np.asarray(projected_positions))

    return H

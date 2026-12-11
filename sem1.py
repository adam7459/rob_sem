import argparse
from se3 import SE3
from so3 import SO3

from time import sleep, perf_counter
import numpy as np
import cv2

from numpy.typing import ArrayLike
from typing import List

from ctu_crs import CRS93

import json


TRAJECTORY_DURATION = 10.0  # seconds
TIME_STEP = 0.1             # seconds
ANGULAR_VELOCITY = 0.457

# 6 * np.pi / 41.25
# 3 revolutions took 41.25 s

rod_points_C = np.array([
    [0, 0, 0],
    [0, 0, 50],
    [0, 50, 100],
    [50, 50, 150],
    [50, 50, 200],
], dtype=float)

rod_points_A = np.array([
    [0, 0, 0],
    [0, 0, 200]
], dtype=float)

def capture_calibration_sample(robot, index, positions):
    # Capture image
    im = robot.grab_image()
    filename = f"takenimage{index:02d}.png"
    cv2.imwrite(filename, im)

    # Get flange pose
    T_flange = robot.fk(robot.get_q())

    # Calculate hoop pose in robot base coordinates
    T_hoop = T_flange @ T_flange_to_hoop

    positions.append({
        "translation_vector": T_hoop[:3, 3].tolist(),
        "flange_pose": T_flange.tolist()
    })

    print(f"Saved calibration sample {index}")

def perform_calibration_sequence(robot):
    positions = []

    movements = [
        [0.13, 0.0, -0.43],
        [0.0, 0.18, 0.0],
        [-0.09, 0.0, 0.0],
        [0.0, -0.18, 0.0],
        [0.0, -0.18, 0.0],
        [0.09, 0.0, 0.0],
        [-0.14, 0.0, 0.0]
    ]

    for i, movement in enumerate(movements, start=1):
        move_robot_by(robot, movement)
        capture_calibration_sample(robot, i, positions)

    with open("hoop_positions.json", "w") as f:
        json.dump(positions, f, indent=4)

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

def get_pose(robot):
    T = robot.fk(robot.get_q())

    translation = T[:3, 3]
    rotation = T[:3, :3]

    return translation, rotation

def find_translation_q_with_ik(robot, translation: ArrayLike, absolute=False, change_z=True):
    t, R = get_pose(robot)
    position_SE3 = SE3(t, SO3(R))

    if not change_z:
        translation[2] = t[2]

    if absolute:
        position_SE3.translation = np.array(translation)
    else:
        position_SE3.translation += np.array(translation)

    ik_q = robot.ik(position_SE3.homogeneous())

    #print(ik_q)

    valid_solutions = [q for q in ik_q if robot.in_limits(q)]

    if not valid_solutions:
        print("No IK solution within joint limits.")
        print(t)
        robot.close()
        exit()

    q_current = robot.get_q()

    q = min(valid_solutions, key=lambda q: angular_distance(q, q_current))

    return q

def angular_distance(q1, q2):
    diff = q1 - q2
    diff = (diff + np.pi) % (2 * np.pi) - np.pi
    return np.linalg.norm(diff)

def move_robot(robot, translation: ArrayLike | None = None,  absolute=False, change_z=True, wait_for_stop=True):
    if translation != None:
        move_q = find_translation_q_with_ik(robot, translation, absolute, change_z)
    else: 
        print("No translation input")
        return False

    if robot.in_limits(move_q):
        robot.move_to_q(move_q)
        if wait_for_stop:
            robot.wait_for_motion_stop()
        return True
    else:
        print("q out of bounds")
        robot.close()
        exit()
        return False

def find_rod_base(robot):
    known_markers = {
        1: [(-5.75, 5.75), (-1.75, 5.75), (-1.75, 1.75), (-5.75, 1.75)],
        2: [(1.75, -1.75), (5.75, -1.75), (5.75, -5.75), (1.75, -5.75)],
    }

    im = robot.grab_image()

    aruco_detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))

    detected_markers, ids, _ = aruco_detector.detectMarkers(im)
    cv2.aruco.drawDetectedMarkers(im, detected_markers, ids)

    #print("Detected markers:", ids)
    #print("Detected corners:", detected_markers)

    pixel_points = []
    world_points = []

    #print(ids)

    for n in range(len(ids[0])):
        marker_id = ids[0][n]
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

    return origin_x,origin_y
    
    """cv2.drawMarker(
        im,
        (origin_x, origin_y), # Center (x, y)
        (0, 0, 255),         # Red (BGR)
        markerType=cv2.MARKER_CROSS,
        markerSize=20,       # Cross size
        thickness=2
    )"""

def circle_from_3_points(points):
    p1 = np.asarray(points[0])
    p2 = np.asarray(points[1])
    p3 = np.asarray(points[2])

    A = 2 * np.array([
        [p2[0] - p1[0], p2[1] - p1[1]],
        [p3[0] - p1[0], p3[1] - p1[1]]
    ])

    b = np.array([
        np.dot(p2, p2) - np.dot(p1, p1),
        np.dot(p3, p3) - np.dot(p1, p1)
    ])

    if abs(np.linalg.det(A)) < 1e-10:
        raise ValueError("The three points are collinear or too close to collinear.")

    center = np.linalg.solve(A, b)
    radius = np.linalg.norm(center - p1)

    # Determine the direction from the order of the measured points
    v1 = p2 - p1
    v2 = p3 - p2
    cross = v1[0] * v2[1] - v1[1] * v2[0]

    if cross > 0:
        direction = "CCW"
    elif cross < 0:
        direction = "CW"
    else:
        direction = "Collinear"

    return center, radius, direction

def apply_homography(point, H, z_scale=0.001):
    p = H @ np.array([point[0], point[1], 1.0])

    p = p / p[2]

    return np.array([
        p[0],
        p[1],
        point[2] * z_scale
    ])

def get_current_angle(start_angle, start_time, direction, omega=ANGULAR_VELOCITY):
    elapsed_time = perf_counter() - start_time

    omega_signed = omega if direction == "CCW" else -omega

    angle = start_angle + omega_signed * elapsed_time

    return angle

def obstacle_parametrised(s):
    rod_points = rod_points_A
    s = np.clip(s, 0.0, 1.0)

    n_segments = len(rod_points) - 1

    segment = min(int(s * n_segments), n_segments - 1)
    local_t = s * n_segments - segment

    return (
        rod_points[segment]
        + local_t * (rod_points[segment + 1] - rod_points[segment])
    )

def get_circle_target(center, radius, z, angle):
    x = center[0] + radius * np.cos(angle)
    y = center[1] + radius * np.sin(angle)
    return np.array([x, y, z])

def get_rotated_rod_point(s, t, center, initial_angle,
                          radius, direction, omega):

    # Point along the rod in its local coordinates [mm]
    point_local = obstacle_parametrised(s) * 0.001

    # Rotation angle of the table
    angle = get_current_angle(
        initial_angle, t, omega, direction
    )

    base_rotated = np.array([
        center[0] + radius * np.cos(angle),
        center[1] + radius * np.sin(angle),
        0.0
    ])

    # Rotation matrix around the table's Z axis
    R = np.array([
        [np.cos(angle - initial_angle), -np.sin(angle - initial_angle), 0],
        [np.sin(angle - initial_angle),  np.cos(angle - initial_angle), 0],
        [0, 0, 1]
    ])

    # Rotate XY position around the table centre
    point_xy = point_local[:2]
    point_rotated = R[:2, :2] @ point_xy

    return base_rotated + np.array([
        point_rotated[0],
        point_rotated[1],
        point_local[2]
    ])



parser = argparse.ArgumentParser()
parser.add_argument("--skip-home", action="store_true")  # unit already homed: skip hard home
args = parser.parse_args()

robot = CRS93() 
robot.initialize(home=not args.skip_home)  # initialize connection to the robot, perform hard and soft home
if args.skip_home:
    robot.soft_home()  # --skip-home skips the hard home only; still land in a known pose


q = robot.get_q()
target_q = q + np.array([
    0.0, 0.0, -np.pi / 4,
    0.0, -np.pi / 4, 0.0
])
#2.8 seconds on average

T_flange_to_hoop = np.eye(4)

# Example only: replace with your measured offset
T_flange_to_hoop[:3, 3] = [0.0, 0.0, 0.135]

H = np.load("H_camera_to_robot.npy")

origin_x, origin_y = find_rod_base(robot)

points = []
start_time = perf_counter()

for i in range(3):
    point = find_rod_base(robot)
    points.append(point)
    sleep(4)

points = np.asarray(points, dtype=np.float32)
H = np.asarray(H, dtype=np.float32)
# Transform pixel coordinates into robot-base XY coordinates
points_robot = cv2.perspectiveTransform(
    points.reshape(1, -1, 2),
    H
)[0]

# Calculate circle in robot coordinates
center, radius, direction = circle_from_3_points(points_robot)

base_xy = points_robot[0]

initial_angle = np.arctan2(
    base_xy[1] - center[1],
    base_xy[0] - center[0]
)

times = np.arange(0, TRAJECTORY_DURATION + TIME_STEP, TIME_STEP)


print("Center [m]:", center)
print("Radius [m]:", radius)
print("Direction:", direction)


test_duration = 4 * np.pi / ANGULAR_VELOCITY

print()


robot.wait_for_motion_stop() # wait until the robot stops
robot.close()  # close the connection

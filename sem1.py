import argparse
from se3 import SE3
from so3 import SO3

import numpy as np
import cv2

from ctu_crs import CRS93

def get_pose(robot):
    q = robot.get_q()
    T = robot.fk(q)

    translation = T[:3, 3]
    rotation = T[:3, :3]

    return translation, rotation

parser = argparse.ArgumentParser()
parser.add_argument("--skip-home", action="store_true")  # unit already homed: skip hard home
args = parser.parse_args()

robot = CRS93()  # set argument tty_dev=None if you are not connected to robot,
# it will allow you to compute FK and IK offline
robot.initialize(home=not args.skip_home)  # initialize connection to the robot, perform hard and soft home
if args.skip_home:
    robot.soft_home()  # --skip-home skips the hard home only; still land in a known pose



q = robot.get_q()  # get current joint configuration
robot.move_to_q(q + [0.0, 0.0, -np.pi/4, 0.0, -np.pi/4, 0.0])  # move robot all values in radians
robot.wait_for_motion_stop() # wait until the robot stops



print("Expected camera name:", robot._camera_name)
im = robot.grab_image()
cv2.imwrite("takenimage.png",im)






robot.wait_for_motion_stop() # wait until the robot stops
robot.close()  # close the connection

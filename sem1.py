import argparse

from ctu_crs import CRS93 # or CRS97

parser = argparse.ArgumentParser()
parser.add_argument("--skip-home", action="store_true")  # unit already homed: skip hard home
args = parser.parse_args()

robot = CRS93()  # set argument tty_dev=None if you are not connected to robot,
# it will allow you to compute FK and IK offline
robot.initialize(home=not args.skip_home)  # initialize connection to the robot, perform hard and soft home
if args.skip_home:
    robot.soft_home()  # --skip-home skips the hard home only; still land in a known pose
q = robot.get_q()  # get current joint configuration
robot.move_to_q(q + [0.1, 0.0, 0.0, 0.0, 0.0, 0.0])  # move robot all values in radians
robot.wait_for_motion_stop() # wait until the robot stops
robot.close()  # close the connection

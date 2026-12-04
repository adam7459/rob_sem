#!/usr/bin/env python3
# Safe the arm before opening the cage: stop, report the pose, release the brakes.
#
# After this exits, the software side is done:
#   - open the cage door   (yellow Arm Power LED turns off)
#   - do your work inside
# Then close the door and run cage_exit.py.

import numpy as np
from ctu_crs import CRS93

robot = CRS93()                 # CRS97 at the other station
robot.initialize(home=False)    # unit stays on; no hard home

if robot.in_motion():
    print('waiting for motion to stop...')
    robot.wait_for_motion_stop()

q = np.asarray(robot.get_q())
flange = robot.fk(q)[:3, 3]
print('q      :', np.round(q, 4).tolist())
print('flange :', np.round(flange, 4).tolist(), 'm')

input('Arm clear of the table? It may drop slightly. Enter to release.')

robot.release()
robot.close()
print('Brakes engaged. Open the cage door (Arm Power LED turns off).')

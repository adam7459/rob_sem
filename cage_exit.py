#!/usr/bin/env python3
# Resume after closing the cage.
#
# Physical steps first, outside this script:
#   - close the cage door
#   - press the Motion Stop button
#   - press the yellow Arm Power button (Arm Power LED on)
# Then run this script to reconnect.

import numpy as np
from ctu_crs import CRS93

input('Close the door, press Motion Stop, then Arm Power. Enter once the LED is on.')

robot = CRS93()                 # CRS97 at the other station
robot.initialize(home=False)    # re-home motors, no hard home
# robot.reset_motors()          # uncomment if a motor LED is blinking in error

print('q      :', np.round(np.asarray(robot.get_q()), 4).tolist())
print('flange :', np.round(robot.fk(robot.get_q())[:3, 3], 4).tolist(), 'm')

robot.close()

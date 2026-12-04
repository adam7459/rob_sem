#!/usr/bin/env python3
# Park the robot and disconnect. Run this before leaving the station.

from ctu_crs import CRS93

robot = CRS93()                 # CRS97 if you're at the other station
robot.initialize(home=False)    # connect, skip the homing routine
robot.soft_home()               # move to home, waits until it stops
robot.close()                   # disconnect

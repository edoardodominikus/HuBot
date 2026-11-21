# Teleoperation plan

Use keyboard steps for the first isolated joint tests. Prefer your Xbox controller for later demonstrations if you already have one. Analog sticks can supply smooth velocity requests with a deadman button, a measured neutral dead zone, rate and acceleration limits, and targets integrated using measured elapsed time. The safety envelope must first be validated on this actual arm. No additional hardware is required for the initial keyboard tests.

The XLeRobot repository was inspected at commit `b017b5e6354bd9f61f4247a920c72622ca0aade0`. It is kept as a reference under `vendor/XLeRobot`. It has not been installed into this environment.

1. `software/examples/0_so100_keyboard_joint_control.py` uses per-joint keyboard mappings and a proportional position loop. It includes handwritten calibration coefficients, calls `robot.connect()`, and automatically moves all joints to a zero pose before accepting keyboard input. Its exit behavior can also return to a start pose. These behaviors are unsuitable for this first arm test. We reuse the idea of incremental input, but use our own guarded terminal program with no default pose.
2. `software/examples/1_so100_keyboard_ee_control.py` adds end effector control. Its kinematics and assumptions require validation for this assembled arm before reuse.
3. `software/examples/5_xlerobot_teleop_xbox.py` imports `lerobot_robot_xlerobot`, uses pygame, maps left and right arms and a base, and includes reset or zero pose logic. Its input function converts many axis readings to booleans. Running that complete program would introduce unapproved dual arm and base behavior. A future single arm adapter can reuse the input mapping ideas while retaining analog magnitudes, a deadman, and the validated safety envelope.

The installed LeRobot release uses `SerialMotorsBus` with Rustypot. Older XLeRobot examples expect earlier LeRobot interfaces and separate robot packages. We do not copy XLeRobot files into LeRobot or mix their dependency sets. Compatibility has been reviewed statically, not validated by moving hardware.

A second follower is not automatically a suitable leader. Mechanical gearing, passive resistance, torque state and calibration differ from a purpose built leader. Keep the second arm disconnected until a separate dual arm plan is approved.

Official references:

1. https://github.com/Vector-Wangel/XLeRobot
2. https://github.com/Vector-Wangel/XLeRobot/blob/b017b5e6354bd9f61f4247a920c72622ca0aade0/software/examples/0_so100_keyboard_joint_control.py
3. https://github.com/Vector-Wangel/XLeRobot/blob/b017b5e6354bd9f61f4247a920c72622ca0aade0/software/examples/5_xlerobot_teleop_xbox.py

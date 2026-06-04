# Tools Layout

This directory is split by responsibility so the vision, IK/FK, calibration, and
pipeline code do not get mixed together.

## `vision/`

FoundationPose, RGB-D capture, Grounded-SAM mask, and realtime visual pose tools.

Common commands:

```bash
./tools/vision/run_foundationpose_realtime.sh
./tools/vision/run_foundationpose_local_realsense.sh
./tools/vision/run_foundationpose_ssh_robot.sh
```

## `motion/`

UnixAI IK/FK, grasp-from-xyz solving, and joint sending helpers.

Common commands:

```bash
/usr/bin/python3.10 tools/motion/solve_grasp_from_xyz.py --test-fk-ik-fk --no-current-seed

/usr/bin/python3.10 tools/motion/solve_grasp_from_xyz.py \
  --xyz 0.53058 0.17181 -0.24556 \
  --approach-axis minus_x \
  --grasp-depths 0.00 0.02 0.04 0.06 0.08 0.10 0.12 0.14 0.16 \
  --y-offsets -0.04 -0.02 0.0 0.02 0.04 \
  --z-offsets -0.06 -0.04 -0.02 0.0 0.02 0.04 0.06 \
  --roll-step-deg 10 \
  --random-seeds 5 \
  --pos-thresh 0.02 \
  --axis-thresh-deg 10 \
  --output-json /tmp/grasp_new_pose.json
```

Send a solved joint JSON:

```bash
export ROS_DOMAIN_ID=128
TARGET_JSON=/tmp/grasp_new_pose.json SIDE=left DURATION=4.0 SEND_BACKEND=action \
  ./tools/motion/ssh_send_arm_joints.sh
```

## `calibration/`

Hand-eye calibration and visualization scripts.

## `pipeline/`

End-to-end one-shot scripts that combine vision, pose conversion, IK, and an
optional final send gate.

## Backup

The pre-reorganization snapshot is in:

```text
tools_backup_20260520_before_reorg/
```

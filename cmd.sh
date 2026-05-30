#!/usr/bin/env bash

# Edit dataset paths and scr_map.encoder_path in the YAML configs.

scene=office0
python -m aceslam.system \
    --config configs/Replica/${scene}.yaml \
    --output outputs/aceslam/replica/${scene} \


# for scene in office0 office1 office2 office3 office4 room0 room1 room2; do
# for iter in 0 1 2; do
# python -m aceslam.system \
#     --config configs/Replica/${scene}.yaml \
#     --output outputs/aceslam/replica/${scene}/${iter} \

# done
# done

# for scene in freiburg1_desk freiburg2_xyz freiburg3_office; do
# for iter in 0 1 2; do
# python -m aceslam.system \
#     --config configs/TUM_RGBD/${scene}.yaml \
#     --output outputs/aceslam/tumrgbd/${scene}/${iter} \

# done
# done



# for scene in freiburg3_sitting_halfsphere freiburg3_sitting_rpy freiburg3_sitting_xyz freiburg3_sitting_static freiburg3_walking_rpy freiburg3_walking_xyz freiburg3_walking_static; do
# for iter in 0 1 2; do
# python -m aceslam.system \
#     --config configs/TUM_RGBD/${scene}.yaml \
#     --output outputs/aceslam/tumrgbd/${scene}/${iter} \

# done
# done

# for scene in scene0059; do
# for iter in 0 1 2; do
# python -m aceslam.system \
#   --config configs/ScanNet/${scene}.yaml \
#   --output outputs/aceslam/scannet/${scene}/${iter} \

# done
# done
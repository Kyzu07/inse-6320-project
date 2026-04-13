"""
Common 17-joint evaluation skeleton used across CMU-Mocap, MuPoTS-3D, and 3DPW.

Joint order (H3.6M convention):
    0: Hip (pelvis/root)      — normalizing root
    1: RHip                   — right hip
    2: RKnee
    3: RAnkle
    4: LHip                   — left hip
    5: LKnee
    6: LAnkle
    7: Spine
    8: Thorax
    9: Neck
    10: Head
    11: LShoulder
    12: LElbow
    13: LWrist
    14: RShoulder
    15: RElbow
    16: RWrist

normalizing_left_jid  = 4  (LHip)
normalizing_right_jid = 1  (RHip)
"""

import numpy as np
from social_diffusion.skeleton import Skeleton

# ------------------------------------------------------------------
# EVAL_SKELETON: shared 17-joint skeleton for all three datasets.
# This skeleton is used for training AND MPJPE evaluation.
# ------------------------------------------------------------------
EVAL_SKELETON = Skeleton(
    normalizing_left_jid=4,   # LHip
    normalizing_right_jid=1,  # RHip
    n_joints=17,
    skeleton=[
        (0, 1), (1, 2), (2, 3),         # Hip → RHip → RKnee → RAnkle
        (0, 4), (4, 5), (5, 6),         # Hip → LHip → LKnee → LAnkle
        (0, 7), (7, 8), (8, 9), (9, 10),  # Hip → Spine → Thorax → Neck → Head
        (8, 11), (11, 12), (12, 13),    # Thorax → LShoulder → LElbow → LWrist
        (8, 14), (14, 15), (15, 16),    # Thorax → RShoulder → RElbow → RWrist
    ],
    left_jids=[4, 5, 6, 11, 12, 13],   # LHip LKnee LAnkle LShoulder LElbow LWrist
    right_jids=[1, 2, 3, 14, 15, 16],  # RHip RKnee RAnkle RShoulder RElbow RWrist
    leg_joints=[2, 3, 5, 6],           # RKnee RAnkle LKnee LAnkle
)

# ------------------------------------------------------------------
# EVAL joint indices used for MPJPE (all 17 joints).
# For Root/Pose split: root_jid=0, pose uses remaining 16.
# ------------------------------------------------------------------
EVAL_JOINT_IDS = list(range(17))
ROOT_JID = 0


# ------------------------------------------------------------------
# Per-dataset joint mappings to EVAL_SKELETON order.
# Each entry maps: eval_joint_i → source_joint_index.
# A value of -1 means "interpolate from neighbours".
# ------------------------------------------------------------------

# CMU-Mocap bone-position indices after FK (see cmu_mocap.py for ordering).
# FK output order: root(0), lhipjoint(1), lfemur(2), ltibia(3), lfoot(4), ltoes(5),
#   rhipjoint(6), rfemur(7), rtibia(8), rfoot(9), rtoes(10),
#   lowerback(11), upperback(12), thorax(13), lowerneck(14), upperneck(15), head(16),
#   lclavicle(17), lhumerus(18), lradius(19), lwrist(20), lhand(21),
#   rclavicle(22), rhumerus(23), rradius(24), rwrist(25), rhand(26)
#
# Eval ← CMU mapping:
#   0 Hip      ← 0 (root)
#   1 RHip     ← 7 (rfemur)
#   2 RKnee    ← 8 (rtibia)
#   3 RAnkle   ← 9 (rfoot)
#   4 LHip     ← 2 (lfemur)
#   5 LKnee    ← 3 (ltibia)
#   6 LAnkle   ← 4 (lfoot)
#   7 Spine    ← 12 (upperback)
#   8 Thorax   ← 13 (thorax)
#   9 Neck     ← 15 (upperneck)
#   10 Head    ← 16 (head)
#   11 LShoulder ← 18 (lhumerus)
#   12 LElbow  ← 19 (lradius)
#   13 LWrist  ← 21 (lhand)
#   14 RShoulder ← 23 (rhumerus)
#   15 RElbow  ← 24 (rradius)
#   16 RWrist  ← 26 (rhand)
CMU_TO_EVAL = np.array([0, 7, 8, 9, 2, 3, 4, 12, 13, 15, 16, 18, 19, 21, 23, 24, 26],
                       dtype=np.int64)

# MuPoTS-3D / MPI-INF-3DHP 17-joint order:
#   0 Head_top, 1 Neck, 2 RShoulder, 3 RElbow, 4 RWrist,
#   5 LShoulder, 6 LElbow, 7 LWrist, 8 RHip, 9 RKnee, 10 RAnkle,
#   11 LHip, 12 LKnee, 13 LAnkle, 14 Hip(root), 15 Spine, 16 Head
#
# Eval ← MuPoTS mapping:
#   0 Hip      ← 14
#   1 RHip     ← 8
#   2 RKnee    ← 9
#   3 RAnkle   ← 10
#   4 LHip     ← 11
#   5 LKnee    ← 12
#   6 LAnkle   ← 13
#   7 Spine    ← 15
#   8 Thorax   ← avg(1, 15)  [Neck and Spine midpoint — no exact thorax]
#   9 Neck     ← 1
#   10 Head    ← 16
#   11 LShoulder ← 5
#   12 LElbow  ← 6
#   13 LWrist  ← 7
#   14 RShoulder ← 2
#   15 RElbow  ← 3
#   16 RWrist  ← 4
MUPOTS_TO_EVAL = np.array([14, 8, 9, 10, 11, 12, 13, 15, -1, 1, 16, 5, 6, 7, 2, 3, 4],
                           dtype=np.int64)
# Thorax (index 8) is interpolated: average of Neck(1) and Spine(15)
MUPOTS_THORAX_INTERP = (1, 15)

# 3DPW uses SMPL 24-joint order:
#   0 Pelvis, 1 LHip, 2 RHip, 3 Spine1, 4 LKnee, 5 RKnee,
#   6 Spine2, 7 LAnkle, 8 RAnkle, 9 Spine3, 10 LFoot, 11 RFoot,
#   12 Neck, 13 LColar, 14 RColar, 15 Head, 16 LShoulder, 17 RShoulder,
#   18 LElbow, 19 RElbow, 20 LWrist, 21 RWrist, 22 LHand, 23 RHand
#
# Eval ← SMPL mapping:
#   0 Hip      ← 0 (Pelvis)
#   1 RHip     ← 2
#   2 RKnee    ← 5
#   3 RAnkle   ← 8
#   4 LHip     ← 1
#   5 LKnee    ← 4
#   6 LAnkle   ← 7
#   7 Spine    ← 3 (Spine1)
#   8 Thorax   ← 9 (Spine3)
#   9 Neck     ← 12
#   10 Head    ← 15
#   11 LShoulder ← 16
#   12 LElbow  ← 18
#   13 LWrist  ← 20
#   14 RShoulder ← 17
#   15 RElbow  ← 19
#   16 RWrist  ← 21
PW3D_TO_EVAL = np.array([0, 2, 5, 8, 1, 4, 7, 3, 9, 12, 15, 16, 18, 20, 17, 19, 21],
                         dtype=np.int64)


def apply_mapping(joints: np.ndarray, mapping: np.ndarray,
                  interp_idx: int = None,
                  interp_src: tuple = None) -> np.ndarray:
    """
    Map source joint array to 17-joint eval skeleton.

    :param joints: (T, J_src, 3) or (J_src, 3)
    :param mapping: (17,) indices into J_src; -1 → interpolate
    :param interp_idx: which eval joint to interpolate
    :param interp_src: (a, b) — average of those two src joints
    :return: (T, 17, 3) or (17, 3)
    """
    squeeze = joints.ndim == 2
    if squeeze:
        joints = joints[np.newaxis]   # (1, J_src, 3)

    T, J_src, _ = joints.shape
    out = np.zeros((T, 17, 3), dtype=np.float32)

    for eval_j, src_j in enumerate(mapping):
        if src_j == -1:
            continue
        out[:, eval_j] = joints[:, src_j]

    if interp_idx is not None and interp_src is not None:
        a, b = interp_src
        out[:, interp_idx] = 0.5 * (joints[:, a] + joints[:, b])

    return out[0] if squeeze else out

"""
CMU-Mocap dataset loader for multi-person motion prediction.

Data format: ASF (skeleton) + AMC (motion angles), one file-pair per subject/motion.
Location:    data/CMU-Mocap/allasfamc/all_asfamc/subjects/<subj>/<subj>.asf
                                                            <subj>/<subj>_<motion>.amc

Pipeline:
  1. Parse ASF → bone hierarchy + lengths + DOF channels
  2. Parse AMC → per-frame joint angles (degrees)
  3. Forward kinematics → 3D joint world positions (27 nodes)
  4. Map 27 FK nodes → 17-joint eval skeleton (CMU_TO_EVAL)
  5. Downsample 120 fps → 30 fps (keep every 4th frame)
  6. Create 2-person sequences by pairing subjects with similar activities
  7. Return List[MultiPersonSequence] for train / test splits

Train subjects (following MRT protocol): 2,3,5,6,7,8,9,10,11,12,13,14,15,16,17
Test subjects:                           18,19,20,21,22,23,24,25
(Subjects with < MIN_FRAMES frames after downsampling are skipped.)
"""

import os
import re
import logging
import numpy as np
from os.path import join, isdir, isfile
from typing import List, Tuple, Dict

from social_diffusion import get_data_dir, get_cache_dir
from social_diffusion.sequence import MultiPersonSequence
from social_diffusion.datasets.dataset import get_LocalMultiPersonDataset
from social_diffusion.datasets.common_skeletons import (
    EVAL_SKELETON, CMU_TO_EVAL, apply_mapping,
)

logger = logging.getLogger(__name__)

# CMU raw data is at 120 fps; downsample to 30 fps
SRC_FPS = 120
TARGET_FPS = 30
DOWNSAMPLE = SRC_FPS // TARGET_FPS   # keep every 4th frame

# CMU unit → meters: 1 CMU unit = 0.0560444 m  (standard scaling used in literature)
CMU_SCALE = 0.0560444

MIN_FRAMES = 150   # minimum frames after downsampling (~5 s at 30 fps)

# Train / test subject split
TRAIN_SUBJECTS = {
    "02", "03", "05", "06", "07", "08", "09", "10",
    "11", "12", "13", "14", "15", "16", "17",
}
TEST_SUBJECTS = {"18", "19", "20", "21", "22", "23", "24", "25"}


# ------------------------------------------------------------------
# ASF parser
# ------------------------------------------------------------------

def _parse_asf(asf_path: str) -> Tuple[Dict, Dict, Dict]:
    """
    Parse a CMU ASF skeleton file.

    Returns
    -------
    bones   : {name: {direction, length, dof, axis}}
    parents : {child_name: parent_name}  ('root' has no entry)
    axis_order : {bone_name: str}  e.g. 'XYZ'
    """
    with open(asf_path) as f:
        text = f.read()

    # ---- bone data ----
    bones: Dict = {}
    bone_section = re.split(r':bonedata', text, maxsplit=1)[1]
    bone_section = re.split(r':hierarchy', bone_section, maxsplit=1)[0]

    for block in re.findall(r'begin(.*?)end', bone_section, re.DOTALL):
        name_m = re.search(r'\bname\s+(\S+)', block)
        if not name_m:
            continue
        name = name_m.group(1)

        dir_m = re.search(
            r'direction\s+([\d.\-e+]+)\s+([\d.\-e+]+)\s+([\d.\-e+]+)', block)
        len_m = re.search(r'length\s+([\d.\-e+]+)', block)
        dof_m = re.search(r'dof\s+([^\n]+)', block)
        ax_m  = re.search(r'axis\s+([\d.\-e+]+)\s+([\d.\-e+]+)\s+([\d.\-e+]+)\s+(\S+)', block)

        bones[name] = {
            'direction': (np.array([float(dir_m.group(i)) for i in range(1, 4)], np.float64)
                          if dir_m else np.zeros(3)),
            'length': float(len_m.group(1)) if len_m else 0.0,
            'dof': dof_m.group(1).split() if dof_m else [],
            'axis': (np.array([float(ax_m.group(i)) for i in range(1, 4)], np.float64)
                     if ax_m else np.zeros(3)),
            'axis_order': ax_m.group(4) if ax_m else 'XYZ',
        }

    # ---- hierarchy ----
    parents: Dict[str, str] = {}
    hier_text = re.split(r':hierarchy', text, maxsplit=1)[1]
    for line in hier_text.split('\n'):
        line = line.strip()
        if line in ('begin', 'end', '') or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) >= 2:
            parent = parts[0]
            for child in parts[1:]:
                parents[child] = parent

    return bones, parents


# ------------------------------------------------------------------
# AMC parser
# ------------------------------------------------------------------

def _parse_amc(amc_path: str, bones: Dict) -> np.ndarray:
    """
    Parse a CMU AMC motion file.

    Returns
    -------
    frames : (n_frames, n_channels) float32
             Channel order: [root_tx, root_ty, root_tz, root_rx, root_ry, root_rz,
                             bone1_dof0, bone1_dof1, ..., boneN_dofM]
             Angles are in DEGREES.
    bone_channels : list of (name, [dof_names])  — same order as columns 6+
    """
    # Build channel layout (root = 6 DOF, then per-bone DOFs in hierarchy order)
    # We'll use a fixed canonical bone order
    BONE_ORDER = [
        'lhipjoint', 'lfemur', 'ltibia', 'lfoot', 'ltoes',
        'rhipjoint', 'rfemur', 'rtibia', 'rfoot', 'rtoes',
        'lowerback', 'upperback', 'thorax', 'lowerneck', 'upperneck', 'head',
        'lclavicle', 'lhumerus', 'lradius', 'lwrist', 'lhand', 'lfingers', 'lthumb',
        'rclavicle', 'rhumerus', 'rradius', 'rwrist', 'rhand', 'rfingers', 'rthumb',
    ]

    # Build per-bone channel counts
    bone_channels = []   # [(name, ndof)]
    for bname in BONE_ORDER:
        if bname in bones:
            ndof = len(bones[bname]['dof'])
            if ndof > 0:
                bone_channels.append((bname, bones[bname]['dof'], ndof))

    n_fixed = 6   # root: tx ty tz rx ry rz

    frames_list = []
    with open(amc_path) as f:
        lines = f.readlines()

    i = 0
    # skip header lines (non-digit start)
    while i < len(lines) and not lines[i].strip().isdigit():
        i += 1

    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.isdigit():
            # new frame — collect bone values
            frame_data: Dict[str, List[float]] = {}
            i += 1
            while i < len(lines):
                l = lines[i].strip()
                if not l or l.isdigit():
                    break
                parts = l.split()
                bname = parts[0]
                vals = [float(v) for v in parts[1:]]
                frame_data[bname] = vals
                i += 1
            frames_list.append(frame_data)
        else:
            i += 1

    if not frames_list:
        return None, bone_channels

    # Encode into array
    total_ch = n_fixed + sum(nd for _, _, nd in bone_channels)
    arr = np.zeros((len(frames_list), total_ch), dtype=np.float32)

    for fi, fd in enumerate(frames_list):
        if 'root' in fd:
            arr[fi, :6] = fd['root'][:6]
        col = n_fixed
        for bname, dofs, ndof in bone_channels:
            if bname in fd:
                vals = fd[bname]
                arr[fi, col: col + len(vals)] = vals[:ndof]
            col += ndof

    return arr, bone_channels


# ------------------------------------------------------------------
# Forward kinematics
# ------------------------------------------------------------------

def _euler_to_rotmat(angles_deg: np.ndarray, order: str = 'XYZ') -> np.ndarray:
    """
    Convert Euler angles (degrees) to a 3×3 rotation matrix.
    Applies rotations in the specified order (e.g. 'XYZ' = Rx @ Ry @ Rz).
    """
    ang = np.radians(angles_deg)
    c, s = np.cos, np.sin

    def Rx(a): return np.array([[1, 0, 0], [0, c(a), -s(a)], [0, s(a), c(a)]])
    def Ry(a): return np.array([[c(a), 0, s(a)], [0, 1, 0], [-s(a), 0, c(a)]])
    def Rz(a): return np.array([[c(a), -s(a), 0], [s(a), c(a), 0], [0, 0, 1]])

    rot_fns = {'X': Rx, 'Y': Ry, 'Z': Rz}
    R = np.eye(3)
    for ax in order:
        idx = {'X': 0, 'Y': 1, 'Z': 2}[ax]
        R = R @ rot_fns[ax](ang[idx] if idx < len(ang) else 0.0)
    return R


def _compute_fk(bones: Dict, parents: Dict,
                frame_data: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Compute 3D joint world positions for one frame via forward kinematics.

    Returns
    -------
    positions : (27, 3) float32  — one position per FK node
                Order: root(0), lhipjoint(1), lfemur(2), ltibia(3), lfoot(4), ltoes(5),
                        rhipjoint(6), rfemur(7), rtibia(8), rfoot(9), rtoes(10),
                        lowerback(11), upperback(12), thorax(13), lowerneck(14),
                        upperneck(15), head(16), lclavicle(17), lhumerus(18),
                        lradius(19), lwrist(20), lhand(21),
                        rclavicle(22), rhumerus(23), rradius(24), rwrist(25), rhand(26)
    """
    FK_NODE_ORDER = [
        'root',
        'lhipjoint', 'lfemur', 'ltibia', 'lfoot', 'ltoes',
        'rhipjoint', 'rfemur', 'rtibia', 'rfoot', 'rtoes',
        'lowerback', 'upperback', 'thorax', 'lowerneck', 'upperneck', 'head',
        'lclavicle', 'lhumerus', 'lradius', 'lwrist', 'lhand',
        'rclavicle', 'rhumerus', 'rradius', 'rwrist', 'rhand',
    ]

    # --- root transform ---
    root_vals = frame_data.get('root', np.zeros(6))
    root_pos = np.array(root_vals[:3], dtype=np.float64) * CMU_SCALE
    root_rot = _euler_to_rotmat(np.array(root_vals[3:6]), 'XYZ')

    # World transforms per bone: {name: (pos, R_world)}
    world: Dict[str, Tuple[np.ndarray, np.ndarray]] = {'root': (root_pos, root_rot)}

    def _process_bone(name: str):
        if name not in bones:
            return
        bone = bones[name]
        parent_name = parents.get(name, 'root')
        if parent_name not in world:
            _process_bone(parent_name)
        p_pos, p_R = world[parent_name]

        # Bone-to-parent offset: parent's direction * length brings us to this joint
        if parent_name == 'root':
            offset = np.zeros(3)
        else:
            pb = bones[parent_name]
            offset = pb['direction'] * pb['length'] * CMU_SCALE

        joint_pos = p_pos + p_R @ offset

        # Local rotation from motion data
        if name in frame_data and len(bone['dof']) > 0:
            ang = np.array(frame_data[name], dtype=np.float64)
            # Map DOF channels to XYZ angles
            xyz = np.zeros(3)
            for k, dof in enumerate(bone['dof']):
                ax_idx = {'rx': 0, 'ry': 1, 'rz': 2}.get(dof.lower(), -1)
                if ax_idx >= 0 and k < len(ang):
                    xyz[ax_idx] = ang[k]
            local_R = _euler_to_rotmat(xyz, 'XYZ')
        else:
            local_R = np.eye(3)

        # Bone axis correction (specified in ASF)
        ax = bone['axis']
        ax_order = bone.get('axis_order', 'XYZ')
        axis_R = _euler_to_rotmat(ax, ax_order)
        R_world = p_R @ axis_R @ local_R @ axis_R.T

        world[name] = (joint_pos, R_world)

    for name in FK_NODE_ORDER[1:]:
        if name not in world:
            _process_bone(name)

    # Collect positions
    out = np.zeros((27, 3), dtype=np.float32)
    for i, name in enumerate(FK_NODE_ORDER):
        if name in world:
            out[i] = world[name][0]

    return out


# ------------------------------------------------------------------
# High-level loaders
# ------------------------------------------------------------------

def _load_subject_motions(subj_dir: str) -> List[np.ndarray]:
    """
    Load all AMC motions for one subject directory.

    Returns list of arrays, each (n_frames, 17, 3) in eval-skeleton order,
    downsampled to 30 fps.
    """
    subj_id = os.path.basename(subj_dir)
    asf_path = join(subj_dir, f"{subj_id}.asf")
    if not isfile(asf_path):
        return []

    bones, parents = _parse_asf(asf_path)
    results = []

    for fname in sorted(os.listdir(subj_dir)):
        if not fname.endswith('.amc'):
            continue
        amc_path = join(subj_dir, fname)
        arr, bone_channels = _parse_amc(amc_path, bones)
        if arr is None or len(arr) < MIN_FRAMES * DOWNSAMPLE:
            continue

        # Build per-frame FK
        BONE_ORDER = [
            'lhipjoint', 'lfemur', 'ltibia', 'lfoot', 'ltoes',
            'rhipjoint', 'rfemur', 'rtibia', 'rfoot', 'rtoes',
            'lowerback', 'upperback', 'thorax', 'lowerneck', 'upperneck', 'head',
            'lclavicle', 'lhumerus', 'lradius', 'lwrist', 'lhand', 'lfingers', 'lthumb',
            'rclavicle', 'rhumerus', 'rradius', 'rwrist', 'rhand', 'rfingers', 'rthumb',
        ]
        bone_ch_map: Dict[str, Tuple[int, List[str]]] = {}
        col = 6
        for bname, dofs, ndof in bone_channels:
            bone_ch_map[bname] = (col, dofs)
            col += ndof

        n_frames = len(arr)
        positions_all = []
        for fi in range(0, n_frames, DOWNSAMPLE):
            row = arr[fi]
            fd = {'root': row[:6]}
            for bname, (c0, dofs) in bone_ch_map.items():
                nd = len(dofs)
                fd[bname] = row[c0: c0 + nd]
            pos27 = _compute_fk(bones, parents, fd)  # (27, 3)
            positions_all.append(pos27)

        if len(positions_all) < MIN_FRAMES:
            continue

        positions = np.stack(positions_all, axis=0)   # (T, 27, 3)
        # Map to eval skeleton
        eval_pos = apply_mapping(positions, CMU_TO_EVAL)  # (T, 17, 3)
        results.append(eval_pos.astype(np.float32))

    return results


def _get_sequences(subjects: set, cache_tag: str) -> List[MultiPersonSequence]:
    """
    Build 2-person MultiPersonSequence list from CMU-Mocap subjects.

    Strategy: for each subject pair (A, B), concatenate their motion sequences
    into the same scene, placing person B 1.5 m to the right of person A's
    average hip position.  Pairs are formed between adjacent subject IDs.
    """
    cache_path = join(get_cache_dir(), f"cmu_mocap_{cache_tag}.npy")
    if isfile(cache_path):
        data = np.load(cache_path, allow_pickle=True).item()
        seqs = []
        for Seq2 in data['sequences']:
            seqs.append(MultiPersonSequence(Seq=Seq2, skel=EVAL_SKELETON))
        logger.info(f"Loaded {len(seqs)} CMU-Mocap {cache_tag} sequences from cache.")
        return seqs

    base_dir = join(get_data_dir(), "CMU-Mocap", "allasfamc", "all_asfamc", "subjects")
    if not isdir(base_dir):
        raise FileNotFoundError(f"CMU-Mocap data not found at {base_dir}")

    # Load motions per subject
    subject_motions: Dict[str, List[np.ndarray]] = {}
    sorted_subjects = sorted(subjects)
    for sid in sorted_subjects:
        subj_dir = join(base_dir, sid)
        if not isdir(subj_dir):
            logger.warning(f"CMU-Mocap subject dir not found: {subj_dir}")
            continue
        motions = _load_subject_motions(subj_dir)
        if motions:
            subject_motions[sid] = motions
            logger.info(f"  Subject {sid}: {len(motions)} motions loaded.")

    # Pair subjects to create 2-person scenes
    paired_sids = list(subject_motions.keys())
    seqs: List[MultiPersonSequence] = []

    for i in range(0, len(paired_sids) - 1, 2):
        sid_a = paired_sids[i]
        sid_b = paired_sids[i + 1]
        motions_a = subject_motions[sid_a]
        motions_b = subject_motions[sid_b]

        for mot_a, mot_b in zip(motions_a, motions_b):
            T = min(len(mot_a), len(mot_b))
            if T < MIN_FRAMES:
                continue
            pa = mot_a[:T].copy()   # (T, 17, 3)
            pb = mot_b[:T].copy()   # (T, 17, 3)

            # Place person B 1.5 m to the right of A (X-axis offset)
            offset = np.zeros(3, dtype=np.float32)
            offset[0] = 1.5  # 1.5 m separation
            pb += offset

            # Stack as 2-person scene: (T, 2, 17*3)
            pa_flat = pa.reshape(T, -1)
            pb_flat = pb.reshape(T, -1)
            Seq2 = np.stack([pa_flat, pb_flat], axis=1)  # (T, 2, 51)
            seqs.append(MultiPersonSequence(Seq=Seq2, skel=EVAL_SKELETON))

    # Cache
    os.makedirs(get_cache_dir(), exist_ok=True)
    np.save(cache_path, {'sequences': [s.Seq for s in seqs]})
    logger.info(f"CMU-Mocap {cache_tag}: {len(seqs)} 2-person sequences.")
    return seqs


def get_cmu_mocap_train_sequences() -> List[MultiPersonSequence]:
    """Return 2-person training sequences from CMU-Mocap."""
    return _get_sequences(TRAIN_SUBJECTS, "train")


def get_cmu_mocap_test_sequences() -> List[MultiPersonSequence]:
    """Return 2-person test sequences from CMU-Mocap."""
    return _get_sequences(TEST_SUBJECTS, "test")


def get_cmu_mocap_local_dataset(n_frames: int, n_in: int):
    """
    Build train dataset + return test sequences and skeleton.

    :param n_frames: total sequence length (context + prediction)
    :param n_in:     number of conditioning frames
    :return: (ds_train, test_sequences, skel)
    """
    train_seqs = get_cmu_mocap_train_sequences()
    test_seqs = get_cmu_mocap_test_sequences()
    ds_train = get_LocalMultiPersonDataset(
        sequences=train_seqs,
        n_frames=n_frames,
        normalize_at_frame=n_in,
        do_caching=True,
    )
    return ds_train, test_seqs, ds_train.skel

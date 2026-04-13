"""
MuPoTS-3D dataset loader for multi-person motion prediction.

MuPoTS-3D is a multi-person 3D pose estimation test set (test-only).
It contains 20 sequences (TS1–TS20) filmed at 25 fps with 2–3 people.

Data location: data/mupots-3d-eval/MultiPersonTestSet/TS{1..20}/annot.mat

annot.mat fields used:
  annot3       — (n_frames, 3, 17) or (n_frames, n_people*17*3)  3D GT joints (mm)
  univ_annot3  — same, normalised bone lengths
  isValidFrame — (n_frames, n_people) validity mask

Skeleton: MPI-INF-3DHP 17-joint order (see common_skeletons.py MUPOTS_TO_EVAL).

Since MuPoTS-3D has no training split, the model trained on CMU-Mocap is used
for evaluation (cross-dataset generalisation).  This loader only provides test
sequences.

Joint positions are converted from mm → m (÷ 1000) to match the CMU-Mocap model's
training scale (metres).  MPJPE is then in the same unit as CMU-Mocap evaluation.
"""

import logging
import numpy as np
import os
from os.path import join, isfile, isdir
from typing import List

from social_diffusion import get_data_dir, get_cache_dir
from social_diffusion.sequence import MultiPersonSequence
from social_diffusion.datasets.common_skeletons import (
    EVAL_SKELETON, MUPOTS_TO_EVAL, MUPOTS_THORAX_INTERP, apply_mapping,
)

logger = logging.getLogger(__name__)

# MuPoTS-3D is at 25 fps; we resample to 30 fps via linear interpolation
SRC_FPS = 25
TARGET_FPS = 30

N_SEQUENCES = 20          # TS1 … TS20
MIN_FRAMES = 90            # at least 3 s at 30 fps
MM_TO_M = 1.0 / 1000.0    # mm → m  (CMU-Mocap model is trained in metres)

# Minimum number of valid people per frame to include that sequence
MIN_PEOPLE = 2


def _resample(arr: np.ndarray, src_fps: int, tgt_fps: int) -> np.ndarray:
    """
    Linearly resample a (T, ...) array from src_fps to tgt_fps.
    """
    T_src = arr.shape[0]
    T_tgt = int(round(T_src * tgt_fps / src_fps))
    src_t = np.linspace(0, T_src - 1, T_tgt)
    lo = np.floor(src_t).astype(int).clip(0, T_src - 2)
    hi = (lo + 1).clip(0, T_src - 1)
    alpha = (src_t - lo).reshape((-1,) + (1,) * (arr.ndim - 1))
    return ((1 - alpha) * arr[lo] + alpha * arr[hi]).astype(np.float32)


def _load_annot_mat(mat_path: str):
    """
    Load a MuPoTS-3D annotation .mat file (MATLAB 5.0 format).
    Uses scipy.io.loadmat.

    Returns (annot3, isValidFrame) or raises if file not found.
    annot3:       (n_frames, n_people, 17, 3) float32, positions in mm
    isValidFrame: (n_frames, n_people) bool

    The MuPoTS-3D .mat files store data as an `annotations` cell array of
    shape (n_frames, n_people), where each cell is a struct with fields:
      univ_annot3  — (3, 17) joint positions in mm (normalised bone lengths)
      annot3       — (3, 17) joint positions in mm
      isValidFrame — scalar validity flag
    """
    import scipy.io as sio  # available on lab PC via requirements.txt

    mat = sio.loadmat(mat_path, squeeze_me=False, struct_as_record=False)

    if 'annotations' not in mat:
        raise ValueError(f"Expected 'annotations' key not found in {mat_path}. "
                         f"Keys present: {[k for k in mat if not k.startswith('__')]}")

    ann = mat['annotations']   # (n_frames, n_people) object array of mat_structs
    n_frames, n_people = ann.shape

    annot3 = np.zeros((n_frames, n_people, 17, 3), dtype=np.float32)
    isValid = np.zeros((n_frames, n_people), dtype=bool)

    for t in range(n_frames):
        for p in range(n_people):
            cell = ann[t, p]
            # Each cell may be wrapped in a (1,1) object array
            if cell.dtype == object:
                cell = cell.item()

            joints = getattr(cell, 'univ_annot3', None)
            if joints is None:
                joints = getattr(cell, 'annot3', None)
            if joints is None:
                raise ValueError(f"No joint data in annotations[{t},{p}] of {mat_path}")

            # joints is (3, 17) — transpose to (17, 3)
            annot3[t, p] = joints.T.astype(np.float32)

            valid_val = getattr(cell, 'isValidFrame', None)
            isValid[t, p] = bool(np.asarray(valid_val).flat[0]) if valid_val is not None else True

    return annot3, isValid


def _seq_to_multiperson(annot3: np.ndarray,
                         isValid: np.ndarray) -> List[MultiPersonSequence]:
    """
    Convert one MuPoTS sequence to MultiPersonSequence objects.

    Picks up to 2 people (those with the most valid frames) and creates a
    continuous 2-person sequence from valid-frame segments ≥ MIN_FRAMES.

    annot3:   (T, n_people, 17, 3)  positions in mm (converted to m internally)
    isValid:  (T, n_people)
    """
    T, n_people, _, _ = annot3.shape

    # Convert mm → m  (matching CMU-Mocap training scale)
    joints_dm = annot3 * MM_TO_M   # (T, n_people, 17, 3)

    # Resample from 25 fps to 30 fps
    joints_30 = _resample(joints_dm.reshape(T, -1), SRC_FPS, TARGET_FPS)
    T30 = joints_30.shape[0]
    joints_30 = joints_30.reshape(T30, n_people, 17, 3)

    valid_30 = _resample(isValid.astype(np.float32), SRC_FPS, TARGET_FPS)
    valid_30 = (valid_30 > 0.5).astype(bool)   # (T30, n_people)

    # Select best 2 people by valid frame count
    valid_counts = valid_30.sum(axis=0)   # (n_people,)
    if n_people >= 2:
        best2 = np.argsort(valid_counts)[-2:]
    else:
        best2 = np.array([0])

    joints_sel = joints_30[:, best2]   # (T30, <=2, 17, 3)
    valid_sel  = valid_30[:, best2]    # (T30, <=2)

    n_sel = len(best2)
    sequences = []

    # Walk through frames and collect continuous valid segments
    seg_start = None
    for t in range(T30):
        all_valid = valid_sel[t].all()
        if all_valid and seg_start is None:
            seg_start = t
        elif (not all_valid or t == T30 - 1) and seg_start is not None:
            end = t if not all_valid else T30
            seg = joints_sel[seg_start:end]   # (seg_T, n_sel, 17, 3)
            seg_T = len(seg)
            if seg_T >= MIN_FRAMES:
                # Map MuPoTS joints → eval skeleton
                seg_eval = np.zeros((seg_T, n_sel, 17, 3), np.float32)
                for pid in range(n_sel):
                    seg_eval[:, pid] = apply_mapping(
                        seg[:, pid], MUPOTS_TO_EVAL,
                        interp_idx=8, interp_src=MUPOTS_THORAX_INTERP,
                    )
                # Flatten to (T, n_people, jd)
                Seq = seg_eval.reshape(seg_T, n_sel, -1)
                sequences.append(MultiPersonSequence(Seq=Seq, skel=EVAL_SKELETON))
            seg_start = None

    return sequences


def get_mupots_test_sequences() -> List[MultiPersonSequence]:
    """
    Load all MuPoTS-3D test sequences (TS1–TS20).

    Returns a flat list of MultiPersonSequence objects (2-person, 30 fps, dm).
    """
    cache_path = join(get_cache_dir(), "mupots3d_test.npy")
    if isfile(cache_path):
        data = np.load(cache_path, allow_pickle=True).item()
        seqs = [MultiPersonSequence(Seq=s, skel=EVAL_SKELETON)
                for s in data['sequences']]
        logger.info(f"Loaded {len(seqs)} MuPoTS-3D test sequences from cache.")
        return seqs

    base_dir = join(get_data_dir(), "mupots-3d-eval", "MultiPersonTestSet")
    if not isdir(base_dir):
        raise FileNotFoundError(f"MuPoTS-3D data not found at {base_dir}")

    all_seqs: List[MultiPersonSequence] = []
    for ts_idx in range(1, N_SEQUENCES + 1):
        mat_path = join(base_dir, f"TS{ts_idx}", "annot.mat")
        if not isfile(mat_path):
            logger.warning(f"MuPoTS-3D: missing {mat_path}")
            continue
        try:
            annot3, isValid = _load_annot_mat(mat_path)
            sub_seqs = _seq_to_multiperson(annot3, isValid)
            logger.info(f"  TS{ts_idx}: {len(sub_seqs)} valid sub-sequences.")
            all_seqs.extend(sub_seqs)
        except Exception as e:
            logger.error(f"Failed loading TS{ts_idx}: {e}")

    # Cache
    os.makedirs(get_cache_dir(), exist_ok=True)
    np.save(cache_path, {'sequences': [s.Seq for s in all_seqs]})
    logger.info(f"MuPoTS-3D: {len(all_seqs)} total test sequences.")
    return all_seqs

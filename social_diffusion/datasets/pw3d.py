"""
3DPW (3D Poses in the Wild) dataset loader for multi-person motion prediction.

Data location: data/3dpw/sequenceFiles.zip
               (extracted to data/3dpw/sequenceFiles/{train,validation,test}/*.pkl)

Each .pkl file contains:
  jointPositions : list[n_people]  each (n_frames, 72)  — 24 SMPL joints × 3, world coords (m)
  campose_valid  : list[n_people]  each (n_frames,)     — frame validity mask
  genders        : list[n_people]

Only sequences with exactly 2 people are used (13 test, 10 train, 4 val).
Joint positions are already in metres; converted to dm (× 10) for MPJPE.

SMPL joint 24-order → 17-joint eval skeleton: see common_skeletons.PW3D_TO_EVAL.
"""

import os
import pickle
import zipfile
import logging
import numpy as np
from os.path import join, isdir, isfile
from typing import List

from social_diffusion import get_data_dir, get_cache_dir
from social_diffusion.sequence import MultiPersonSequence
from social_diffusion.datasets.dataset import get_LocalMultiPersonDataset
from social_diffusion.datasets.common_skeletons import (
    EVAL_SKELETON, PW3D_TO_EVAL, apply_mapping,
)

logger = logging.getLogger(__name__)

FPS = 30
MIN_FRAMES = 90          # at least 3 s
M_TO_DM = 10.0           # metres → decimetres (paper reports MPJPE in dm)
ZIP_NAME = "sequenceFiles.zip"
EXTRACTED_DIR = "sequenceFiles"


# ------------------------------------------------------------------
# Extraction helper
# ------------------------------------------------------------------

def _ensure_extracted(data_dir: str) -> str:
    """
    Extract sequenceFiles.zip if not already done.
    Returns path to extracted sequenceFiles/ directory.
    """
    zip_path = join(data_dir, ZIP_NAME)
    extract_dir = join(data_dir, EXTRACTED_DIR)

    if isdir(extract_dir):
        return extract_dir

    if not isfile(zip_path):
        raise FileNotFoundError(
            f"3DPW zip not found at {zip_path}. "
            "Download from https://virtualhumans.mpi-inf.mpg.de/3dpw/"
        )

    logger.info(f"Extracting {zip_path} …")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    logger.info("Extraction complete.")
    return extract_dir


# ------------------------------------------------------------------
# Single-file loader
# ------------------------------------------------------------------

def _load_pkl(pkl_path: str) -> List[np.ndarray]:
    """
    Load one 3DPW .pkl sequence file.

    Returns list of (T, 17, 3) float32 arrays (one per person, dm units),
    or [] if the sequence has < 2 valid people.
    """
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    joint_positions = data['jointPositions']   # list of (T, 72) arrays
    campose_valid = data.get('campose_valid', None)
    n_people = len(joint_positions)

    if n_people < 2:
        return []

    people_joints = []
    people_valid = []

    for pid in range(n_people):
        jp = joint_positions[pid]           # (T, 72)
        T = jp.shape[0]
        joints_24 = jp.reshape(T, 24, 3)   # (T, 24, 3) in metres
        joints_dm = joints_24 * M_TO_DM    # → decimetres

        if campose_valid is not None and pid < len(campose_valid):
            valid = campose_valid[pid].astype(bool)   # (T,)
        else:
            valid = np.ones(T, dtype=bool)

        people_joints.append(joints_dm.astype(np.float32))
        people_valid.append(valid)

    # Use first 2 people only
    joints_a = people_joints[0]   # (T, 24, 3)
    joints_b = people_joints[1]   # (T, 24, 3)
    valid_a   = people_valid[0]
    valid_b   = people_valid[1]
    T = min(len(joints_a), len(joints_b))

    # Combined validity: both people must be visible
    joint_valid = valid_a[:T] & valid_b[:T]

    # Keep longest continuous valid segment
    segments = []
    seg_start = None
    for t in range(T):
        if joint_valid[t] and seg_start is None:
            seg_start = t
        elif (not joint_valid[t] or t == T - 1) and seg_start is not None:
            end = t if not joint_valid[t] else T
            if end - seg_start >= MIN_FRAMES:
                segments.append((seg_start, end))
            seg_start = None

    result = []
    for s, e in segments:
        seg_a = apply_mapping(joints_a[s:e], PW3D_TO_EVAL)   # (seg_T, 17, 3)
        seg_b = apply_mapping(joints_b[s:e], PW3D_TO_EVAL)   # (seg_T, 17, 3)
        seg_T = e - s
        result.append((seg_a.astype(np.float32),
                        seg_b.astype(np.float32),
                        seg_T))

    return result


# ------------------------------------------------------------------
# High-level loaders
# ------------------------------------------------------------------

def _get_sequences(splits: List[str], cache_tag: str) -> List[MultiPersonSequence]:
    """
    Load 3DPW sequences for the given split(s).
    Only sequences with 2 people are included.
    """
    cache_path = join(get_cache_dir(), f"pw3d_{cache_tag}.npy")
    if isfile(cache_path):
        data = np.load(cache_path, allow_pickle=True).item()
        seqs = [MultiPersonSequence(Seq=s, skel=EVAL_SKELETON)
                for s in data['sequences']]
        logger.info(f"Loaded {len(seqs)} 3DPW {cache_tag} sequences from cache.")
        return seqs

    data_dir = join(get_data_dir(), "3dpw")
    seq_dir = _ensure_extracted(data_dir)

    all_seqs: List[MultiPersonSequence] = []

    for split in splits:
        split_dir = join(seq_dir, split)
        if not isdir(split_dir):
            logger.warning(f"3DPW split dir not found: {split_dir}")
            continue

        pkl_files = sorted(f for f in os.listdir(split_dir) if f.endswith('.pkl'))
        logger.info(f"3DPW {split}: {len(pkl_files)} files.")

        for fname in pkl_files:
            pkl_path = join(split_dir, fname)
            try:
                segments = _load_pkl(pkl_path)
            except Exception as e:
                logger.warning(f"  Skipping {fname}: {e}")
                continue

            for (seg_a, seg_b, seg_T) in segments:
                pa_flat = seg_a.reshape(seg_T, -1)   # (T, 51)
                pb_flat = seg_b.reshape(seg_T, -1)   # (T, 51)
                Seq2 = np.stack([pa_flat, pb_flat], axis=1)  # (T, 2, 51)
                all_seqs.append(MultiPersonSequence(Seq=Seq2, skel=EVAL_SKELETON))

        logger.info(f"  → {len(all_seqs)} total sequences so far.")

    # Cache
    os.makedirs(get_cache_dir(), exist_ok=True)
    np.save(cache_path, {'sequences': [s.Seq for s in all_seqs]})
    logger.info(f"3DPW {cache_tag}: {len(all_seqs)} 2-person sequences cached.")
    return all_seqs


def get_pw3d_train_sequences() -> List[MultiPersonSequence]:
    """Return 2-person training sequences from 3DPW (train + validation splits)."""
    return _get_sequences(['train', 'validation'], 'train')


def get_pw3d_test_sequences() -> List[MultiPersonSequence]:
    """Return 2-person test sequences from 3DPW."""
    return _get_sequences(['test'], 'test')


def get_pw3d_local_dataset(n_frames: int, n_in: int):
    """
    Build train dataset + return test sequences and skeleton.

    :param n_frames: total sequence length (context + prediction)
    :param n_in:     number of conditioning frames
    :return: (ds_train, test_sequences, skel)
    """
    train_seqs = get_pw3d_train_sequences()
    test_seqs = get_pw3d_test_sequences()
    ds_train = get_LocalMultiPersonDataset(
        sequences=train_seqs,
        n_frames=n_frames,
        normalize_at_frame=n_in - 1,  # last context frame; n_in would be OOB during inference
        do_caching=True,
        normalize=True,   # centre trajectories at the last context frame (relative prediction)
    )
    return ds_train, test_seqs, ds_train.skel

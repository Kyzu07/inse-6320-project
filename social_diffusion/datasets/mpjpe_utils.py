"""
MPJPE evaluation utilities for multi-person motion prediction.

Supports:
  - MPJPE       : mean per-joint position error (all joints)
  - Root MPJPE  : error at the root (hip) joint only  — Table 2 "Root"
  - Pose MPJPE  : MPJPE after subtracting predicted & GT root positions
                  (translation-invariant)              — Table 2 "Pose"

All inputs/outputs are in the same unit as the joint positions (dm for paper tables).

Notation
--------
pred : (T, n_people, J, 3)  predicted joint positions
gt   : (T, n_people, J, 3)  ground-truth joint positions
root_jid : int  index of the root (hip) joint  (0 for EVAL_SKELETON)
"""

import numpy as np
from typing import List, Dict


ROOT_JID = 0   # index of Hip/Pelvis in EVAL_SKELETON


# ------------------------------------------------------------------
# Core per-frame MPJPE
# ------------------------------------------------------------------

def _per_joint_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    Compute per-joint L2 error.

    :param pred: (..., J, 3)
    :param gt:   (..., J, 3)
    :return:     (..., J)  L2 norm per joint
    """
    return np.linalg.norm(pred - gt, axis=-1)


def mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Mean Per-Joint Position Error averaged over all joints, people, and frames.

    :param pred: (T, n_people, J, 3)
    :param gt:   (T, n_people, J, 3)
    :return: scalar MPJPE
    """
    err = _per_joint_error(pred, gt)   # (T, n_people, J)
    return float(err.mean())


def root_mpjpe(pred: np.ndarray, gt: np.ndarray,
               root_jid: int = ROOT_JID) -> float:
    """
    MPJPE computed at the root joint only.

    :param pred: (T, n_people, J, 3)
    :param gt:   (T, n_people, J, 3)
    :return: scalar root MPJPE
    """
    pred_root = pred[:, :, root_jid]   # (T, n_people, 3)
    gt_root   = gt[:, :, root_jid]
    err = np.linalg.norm(pred_root - gt_root, axis=-1)  # (T, n_people)
    return float(err.mean())


def pose_mpjpe(pred: np.ndarray, gt: np.ndarray,
               root_jid: int = ROOT_JID) -> float:
    """
    MPJPE after aligning root joint (subtract root translation from both).
    This measures pose error independent of global position.

    :param pred: (T, n_people, J, 3)
    :param gt:   (T, n_people, J, 3)
    :return: scalar pose MPJPE
    """
    pred_c = pred - pred[:, :, root_jid: root_jid + 1]   # (T, n_people, J, 3)
    gt_c   = gt   - gt[:, :, root_jid: root_jid + 1]
    err = _per_joint_error(pred_c, gt_c)   # (T, n_people, J)
    return float(err.mean())


# ------------------------------------------------------------------
# Horizon evaluation
# ------------------------------------------------------------------

def frames_at_seconds(seconds: List[float], fps: int = 30) -> List[int]:
    """Convert list of time horizons (seconds) to frame indices (1-indexed)."""
    return [int(round(s * fps)) for s in seconds]


EVAL_SECONDS = [1.0, 2.0, 3.0]
EVAL_FRAMES  = frames_at_seconds(EVAL_SECONDS, fps=30)  # [30, 60, 90]


def evaluate_at_horizons(
    pred_seq: np.ndarray,
    gt_seq: np.ndarray,
    context_frames: int,
    fps: int = 30,
    seconds: List[float] = None,
    root_jid: int = ROOT_JID,
) -> Dict[str, Dict[float, float]]:
    """
    Evaluate MPJPE, Root-MPJPE, and Pose-MPJPE at multiple time horizons.

    The prediction starts AFTER `context_frames` and we evaluate at
    context_frames + horizon_frame.

    :param pred_seq: (T_total, n_people, J*3) OR (T_total, n_people, J, 3)
    :param gt_seq:   same shape
    :param context_frames: number of conditioning frames (prediction starts here)
    :param fps:      frame rate
    :param seconds:  time horizons to evaluate at (default [1.0, 2.0, 3.0])
    :param root_jid: index of root joint
    :return: dict with keys 'mpjpe', 'root', 'pose', each mapping seconds → error
    """
    if seconds is None:
        seconds = EVAL_SECONDS

    # Reshape to (T, n_people, J, 3) if flat
    def _ensure_4d(arr):
        if arr.ndim == 3:
            T, P, JD = arr.shape
            J = JD // 3
            return arr.reshape(T, P, J, 3)
        return arr

    pred_seq = _ensure_4d(pred_seq)
    gt_seq   = _ensure_4d(gt_seq)

    results = {'mpjpe': {}, 'root': {}, 'pose': {}}

    for s in seconds:
        horizon_f = int(round(s * fps))
        t = context_frames + horizon_f - 1   # frame index (0-based)
        if t >= len(pred_seq) or t >= len(gt_seq):
            continue

        p = pred_seq[t: t + 1]   # (1, n_people, J, 3)
        g = gt_seq[t: t + 1]

        results['mpjpe'][s] = mpjpe(p, g)
        results['root'][s]  = root_mpjpe(p, g, root_jid)
        results['pose'][s]  = pose_mpjpe(p, g, root_jid)

    return results


def average_results_over_sequences(
    per_seq_results: List[Dict[str, Dict[float, float]]],
) -> Dict[str, Dict[float, float]]:
    """
    Average evaluation results across multiple sequences.

    :param per_seq_results: list of dicts from evaluate_at_horizons()
    :return: averaged dict with same structure
    """
    from collections import defaultdict
    sums  = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(lambda: defaultdict(int))

    for res in per_seq_results:
        for metric, horizon_dict in res.items():
            for s, val in horizon_dict.items():
                sums[metric][s]   += val
                counts[metric][s] += 1

    averaged = {metric: {} for metric in ('mpjpe', 'root', 'pose')}
    for metric in sums:
        averaged[metric] = {
            s: sums[metric][s] / counts[metric][s]
            for s in sums[metric]
        }
    return averaged


def format_results_table(
    results: Dict[str, Dict[float, float]],
    seconds: List[float] = None,
    dataset_name: str = "",
) -> str:
    """
    Format MPJPE evaluation results as a readable table string.

    :param results:      output of average_results_over_sequences()
    :param seconds:      time horizons
    :param dataset_name: label for the table header
    :return: multi-line string
    """
    if seconds is None:
        seconds = EVAL_SECONDS

    header = f"\n{'='*55}\n  MPJPE Results — {dataset_name}\n{'='*55}"
    col_w = 10
    row_fmt = "{:<12}" + ("{:>" + str(col_w) + "}" ) * len(seconds)

    header_row = row_fmt.format("Metric", *[f"{s:.0f}s" for s in seconds])
    sep = "-" * (12 + col_w * len(seconds))

    rows = [header, header_row, sep]

    for metric, label in [('mpjpe', 'MPJPE↓'), ('root', 'Root↓'), ('pose', 'Pose↓')]:
        vals = [f"{results[metric].get(s, float('nan')):.4f}" for s in seconds]
        rows.append(row_fmt.format(label, *vals))

    rows.append(sep)
    return "\n".join(rows)

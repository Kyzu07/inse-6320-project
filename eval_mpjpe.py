"""
MPJPE evaluation script for CMU-Mocap, MuPoTS-3D, and 3DPW.

Loads a trained Social Diffusion model, generates predictions on the test set,
and computes MPJPE / Root-MPJPE / Pose-MPJPE at 1s, 2s, 3s horizons.
Results are saved to output/eval/{dataset}_mpjpe.json and printed as a table.

Usage:
    python eval_mpjpe.py --dataset cmu_mocap
    python eval_mpjpe.py --dataset pw3d
    python eval_mpjpe.py --dataset mupots3d   # uses CMU-Mocap-trained model
    python eval_mpjpe.py --dataset all         # runs all three
"""

import argparse
import json
import os
import logging
import numpy as np
import torch
from os.path import join, isdir
from os import makedirs
from einops import repeat
from tqdm import tqdm

from social_diffusion import get_output_dir
from social_diffusion.train import load_socdiff
from social_diffusion.datasets.mpjpe_utils import (
    evaluate_at_horizons,
    average_results_over_sequences,
    format_results_table,
    EVAL_SECONDS,
    ROOT_JID,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Dataset / model configs
# ------------------------------------------------------------------

CONFIGS = {
    "cmu_mocap": {
        "model_tag":  "cmu",
        "n_in":       25,
        "n_frames":   115,
        "n_person":   2,
        "hidden_dim": 192,
        "fps":        30,
    },
    "pw3d": {
        "model_tag":  "pw3d",
        "n_in":       25,
        "n_frames":   115,
        "n_person":   2,
        "hidden_dim": 192,
        "fps":        30,
    },
    "mupots3d": {
        # MuPoTS is test-only → use CMU-Mocap trained model
        "model_tag":  "cmu",
        "n_in":       25,
        "n_frames":   115,
        "n_person":   2,
        "hidden_dim": 192,
        "fps":        30,
    },
}


def _model_dir(model_tag: str, n_in: int, n_frames: int, hidden_dim: int) -> str:
    return join(
        get_output_dir(),
        f"models/socdiff_{model_tag}_nin{n_in}_nframes{n_frames}_hidden{hidden_dim}",
    )


def _load_model_and_dataset(dataset: str):
    """Load trained model + train dataset for standardisation."""
    cfg = CONFIGS[dataset]
    n_in, n_frames = cfg["n_in"], cfg["n_frames"]
    hidden_dim, n_person = cfg["hidden_dim"], cfg["n_person"]
    tag = cfg["model_tag"]

    # Load dataset for standardisation params
    if tag == "cmu":
        from social_diffusion.datasets.cmu_mocap import get_cmu_mocap_local_dataset
        ds_train, _, skel = get_cmu_mocap_local_dataset(n_frames=n_frames, n_in=n_in)
    else:  # pw3d
        from social_diffusion.datasets.pw3d import get_pw3d_local_dataset
        ds_train, _, skel = get_pw3d_local_dataset(n_frames=n_frames, n_in=n_in)

    mdir = _model_dir(tag, n_in, n_frames, hidden_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, ema_diffusion = load_socdiff(
        model_dir=mdir,
        n_in=n_in,
        n_frames=n_frames,
        hidden_dim=hidden_dim,
        epoch=49,
        skel=skel,
        n_person=n_person,
        device=device,
    )
    return ds_train, ema_diffusion, skel, cfg


def _get_test_sequences(dataset: str):
    """Load test sequences for the given dataset."""
    if dataset == "cmu_mocap":
        from social_diffusion.datasets.cmu_mocap import get_cmu_mocap_test_sequences
        return get_cmu_mocap_test_sequences()
    elif dataset == "pw3d":
        from social_diffusion.datasets.pw3d import get_pw3d_test_sequences
        return get_pw3d_test_sequences()
    elif dataset == "mupots3d":
        from social_diffusion.datasets.mupots3d import get_mupots_test_sequences
        return get_mupots_test_sequences()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def _predict_one(ema_diffusion, ds_train, Seq: np.ndarray,
                 n_in: int, n_frames: int, n_person: int,
                 n_joints_d: int, n_samples: int = 8) -> np.ndarray:
    """
    Generate n_samples predictions for one test sequence.

    :param Seq: (T_gt, n_person, n_joints_d) ground-truth sequence
    :return:    (n_samples, n_frames, n_person, n_joints_d) predictions
    """
    P = np.zeros((n_frames, n_person, n_joints_d), dtype=np.float32)
    ctx = min(n_in, len(Seq))
    P[:ctx] = Seq[:ctx]
    Seq_hat = ema_diffusion.ema_model.predict(
        P, ds_train=ds_train, n_samples=n_samples
    )  # (n_samples, n_frames, n_person, n_joints_d)
    return Seq_hat


def _undo_local_rep(Seq_hat: np.ndarray, skel) -> np.ndarray:
    """
    Reshape model output to global joint positions.

    predict() already calls undo_batch_entry, so Seq_hat is in global space
    (n_samples, T, n_person, J*3).  Just reshape to (..., J, 3).

    :param Seq_hat: (n_samples, T, n_person, J*3)
    :return:        (n_samples, T, n_person, J, 3)
    """
    ns, T, P, JD = Seq_hat.shape
    J = skel.parent_skel.n_joints
    assert JD == J * 3, f"Expected {J*3} dims, got {JD}"
    return Seq_hat.reshape(ns, T, P, J, 3).astype(np.float32)


def run_eval(dataset: str, n_samples: int = 8) -> dict:
    """
    Full evaluation pipeline for one dataset.

    :param dataset:   one of 'cmu_mocap', 'pw3d', 'mupots3d'
    :param n_samples: diffusion samples per sequence
    :return: averaged results dict
    """
    print(f"\n{'='*60}")
    print(f"  Evaluating MPJPE on: {dataset.upper()}")
    print(f"{'='*60}")

    ds_train, ema_diffusion, skel, cfg = _load_model_and_dataset(dataset)
    test_seqs = _get_test_sequences(dataset)

    n_in      = cfg["n_in"]
    n_frames  = cfg["n_frames"]
    n_person  = cfg["n_person"]
    fps       = cfg["fps"]
    n_joints_d = skel.parent_skel.n_joints * 3   # 17 * 3 = 51

    per_seq_results = []

    for seq_idx, test_seq in enumerate(tqdm(test_seqs, desc=f"{dataset}")):
        Seq = test_seq.Seq   # (T_gt, n_person, n_joints_d_local) or global
        T_gt = len(Seq)

        if T_gt < n_in + 1:
            logger.warning(f"Sequence {seq_idx} too short ({T_gt} frames), skipping.")
            continue

        # Undo standardization in test_seq (Seq is in raw global space for GT)
        gt_global = Seq.reshape(T_gt, n_person, -1, 3)   # (T, P, J, 3)
        if gt_global.shape[2] != skel.parent_skel.n_joints:
            # Seq is in local rep — convert back
            gt_arr = np.zeros((T_gt, n_person, skel.parent_skel.n_joints, 3),
                              np.float32)
            for pi in range(n_person):
                g = skel.from_local(Seq[:, pi])
                gt_arr[:, pi] = g.reshape(T_gt, -1, 3)
            gt_global = gt_arr

        # Generate predictions (in local representation)
        Seq_hat = _predict_one(
            ema_diffusion, ds_train, Seq,
            n_in=n_in, n_frames=n_frames, n_person=n_person,
            n_joints_d=skel.jd_without_normalization(),
            n_samples=n_samples,
        )   # (n_samples, n_frames, n_person, jd_local)

        # Convert predictions to global joint positions
        pred_global = _undo_local_rep(Seq_hat, skel)  # (n_samples, n_frames, P, J, 3)

        # Average over samples
        pred_mean = pred_global.mean(axis=0)   # (n_frames, P, J, 3)

        # Evaluate at time horizons
        res = evaluate_at_horizons(
            pred_seq=pred_mean,
            gt_seq=gt_global[:n_frames],
            context_frames=n_in,
            fps=fps,
            seconds=EVAL_SECONDS,
            root_jid=ROOT_JID,
        )
        per_seq_results.append(res)

    if not per_seq_results:
        logger.warning(f"No sequences evaluated for {dataset} — skipping.")
        return {}

    avg = average_results_over_sequences(per_seq_results)
    print(format_results_table(avg, EVAL_SECONDS, dataset_name=dataset))

    # Save to file
    eval_dir = join(get_output_dir(), "eval")
    if not isdir(eval_dir):
        makedirs(eval_dir)
    out_path = join(eval_dir, f"{dataset}_mpjpe.json")
    with open(out_path, 'w') as f:
        # Convert float keys to str for JSON serialisation
        serialisable = {
            metric: {str(s): v for s, v in horizon_d.items()}
            for metric, horizon_d in avg.items()
        }
        json.dump(serialisable, f, indent=2)
    print(f"Results saved to {out_path}")
    return avg


def main():
    parser = argparse.ArgumentParser(description="MPJPE evaluation for Social Diffusion")
    parser.add_argument(
        "--dataset",
        choices=["cmu_mocap", "pw3d", "mupots3d", "all"],
        default="all",
        help="Dataset to evaluate (default: all)",
    )
    parser.add_argument(
        "--n_samples", type=int, default=8,
        help="Number of diffusion samples per test sequence",
    )
    args = parser.parse_args()

    if args.dataset == "all":
        datasets = ["cmu_mocap", "pw3d", "mupots3d"]
    else:
        datasets = [args.dataset]

    all_results = {}
    for ds in datasets:
        all_results[ds] = run_eval(ds, n_samples=args.n_samples)

    # Summary
    print("\n\n" + "="*65)
    print("  SUMMARY — MPJPE at 1s / 2s / 3s  (dm, lower is better)")
    print("="*65)
    seconds = EVAL_SECONDS
    header = f"{'Dataset':<15}" + "".join(f"{'MPJPE@'+str(int(s))+'s':>10}" for s in seconds)
    print(header)
    for ds, res in all_results.items():
        if not res:
            vals = "".join(f"{'N/A':>10}" for _ in seconds)
        else:
            vals = "".join(f"{res['mpjpe'].get(s, float('nan')):>10.4f}" for s in seconds)
        print(f"{ds:<15}{vals}")
    print("="*65)


if __name__ == "__main__":
    main()

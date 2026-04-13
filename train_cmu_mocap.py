"""
Train Social Diffusion on CMU-Mocap multi-person sequences.

Config (follows MRT evaluation protocol):
  n_person  = 2       (paired subjects)
  n_in      = 25      (~0.83 s context at 30 fps)
  n_frames  = 115     (25 context + 90 prediction = 3 s horizon)
  hidden_dim = 192

Predictions are saved to output/results/cmu_mocap/pred.npy
  shape: (n_test_seqs, N_SAMPLES, T_max, 2, 51)
"""

from social_diffusion import get_output_dir
from os.path import join, isdir
from os import makedirs

from social_diffusion.datasets.cmu_mocap import (
    get_cmu_mocap_local_dataset,
    get_cmu_mocap_test_sequences,
)
from social_diffusion.train import train_socdiff
import numpy as np

N_SAMPLES = 8
N_IN      = 25
N_FRAMES  = 115      # 25 context + 90 prediction (3 s at 30 fps)
N_PERSON  = 2
HIDDEN_DIM = 128 + 64


def train():
    print("Training Social Diffusion on CMU-Mocap …")

    model_dir = join(
        get_output_dir(),
        f"models/socdiff_cmu_nin{N_IN}_nframes{N_FRAMES}_hidden{HIDDEN_DIM}",
    )

    ds_train, _, skel = get_cmu_mocap_local_dataset(n_frames=N_FRAMES, n_in=N_IN)

    training_data = train_socdiff(
        model_dir=model_dir,
        ds_train=ds_train,
        n_in=N_IN,
        n_frames=N_FRAMES,
        n_person=N_PERSON,
        hidden_dim=HIDDEN_DIM,
    )

    # Run inference on test sequences
    ema_diffusion = training_data["ema_diffusion"]
    test_seqs = get_cmu_mocap_test_sequences()

    n_joints_d = skel.jd_without_normalization()   # 17 * 3 = 51

    OUT = []
    for test_seq in test_seqs:
        Seq = test_seq.Seq   # (T, 2, 51)
        T = len(Seq)
        P = np.zeros((N_FRAMES, N_PERSON, n_joints_d), dtype=np.float32)
        P[:N_IN] = Seq[:N_IN]
        Seq_hat = ema_diffusion.ema_model.predict(
            P, ds_train=ds_train, n_samples=N_SAMPLES
        )
        OUT.append(Seq_hat)

    outpath = join(get_output_dir(), "results", "cmu_mocap")
    if not isdir(outpath):
        makedirs(outpath)
    fname = join(outpath, "pred.npy")
    np.save(fname, np.array(OUT, dtype=object))   # ragged — test seqs vary in length
    print(f"Predictions saved to {fname}")


if __name__ == "__main__":
    train()

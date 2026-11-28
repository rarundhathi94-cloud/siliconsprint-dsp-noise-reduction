
import argparse
import csv
import glob
import os
import re
import time

import numpy as np
from scipy.interpolate import interp1d
from scipy.io import wavfile
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import istft, stft

FS = 16000
N_SAMPLES = 80000
NFFT = 1024
HOP = 256


# --------------------------------------------------------------------------
# Stage 1: impulse (click) removal
# --------------------------------------------------------------------------
def remove_impulses(x, win=9, k=8.0):

    med = median_filter(x, size=win, mode="nearest")
    dev = x - med
    sigma = 1.4826 * np.median(np.abs(dev)) + 1e-12
    bad = np.abs(dev) > k * sigma
    if bad.any():
        x = x.copy()
        x[bad] = med[bad]
    return x, int(bad.sum())


# --------------------------------------------------------------------------
# Stage 2: tonal / narrowband interference suppression
# --------------------------------------------------------------------------
def tonal_gain(mag, strength=3.0, persist_frames=61, env_bins=31):

    pers = median_filter(mag, size=(1, persist_frames), mode="nearest")
    env = median_filter(pers, size=(env_bins, 1), mode="nearest")
    ratio = pers / (env + 1e-10)
    gain = 1.0 / np.clip(ratio / strength, 1.0, None)
    # spectral leakage: also dip the immediate neighbours of a flagged bin
    neigh = np.minimum(np.roll(gain, 1, axis=0), np.roll(gain, -1, axis=0))
    gain = np.minimum(gain, np.sqrt(neigh))
    return np.clip(gain, 0.02, 1.0)


# --------------------------------------------------------------------------
# Stage 3: broadband noise reduction
# --------------------------------------------------------------------------
def noise_psd(power, win=100, pct=10, step=5):

    T = power.shape[1]
    half = win // 2
    centers = np.unique(np.append(np.arange(0, T, step), T - 1))
    est = np.empty((power.shape[0], len(centers)))
    for i, t in enumerate(centers):
        est[:, i] = np.percentile(power[:, max(0, t - half):min(T, t + half)], pct, axis=1)
    if len(centers) > 1:
        est = interp1d(centers, est, axis=1, kind="linear")(np.arange(T))
    else:
        est = np.repeat(est, T, axis=1)
    est = est * 2.5  # a low percentile of noise power underestimates its mean
    return uniform_filter1d(est, size=9, axis=1, mode="nearest")


def wiener_gain(X, npsd, alpha=0.96, floor=0.12):

    P = np.abs(X) ** 2
    G = np.empty_like(P)
    prev = P[:, 0]
    for t in range(P.shape[1]):
        post = P[:, t] / (npsd[:, t] + 1e-12)
        prio = alpha * prev + (1 - alpha) * np.maximum(post - 1, 0)
        g = np.maximum(prio / (1 + prio), floor)
        G[:, t] = g
        prev = (g ** 2) * post
    return G


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def recover(mixture):

    x = np.nan_to_num(np.asarray(mixture, dtype=np.float64).ravel())
    n_in = len(x)

    x, _ = remove_impulses(x)

    _, _, X = stft(x, fs=FS, window="hann", nperseg=NFFT, noverlap=NFFT - HOP)
    X = X * tonal_gain(np.abs(X))
    X = X * wiener_gain(X, noise_psd(np.abs(X) ** 2))
    _, y = istft(X, fs=FS, window="hann", nperseg=NFFT, noverlap=NFFT - HOP)

    y = y[:n_in] if len(y) >= n_in else np.pad(y, (0, n_in - len(y)))
    y = np.clip(np.nan_to_num(y), -1.0, 1.0).astype(np.float32)
    return y


solve = process = recover  # aliases in case the organisers expect another name


def validate_output(y, n_expected=N_SAMPLES):
   
    problems = []
    if not isinstance(y, np.ndarray) or y.ndim != 1:
        problems.append("output is not a 1-D numpy array")
    elif len(y) != n_expected:
        problems.append(f"length {len(y)} != {n_expected}")
    if not np.all(np.isfinite(y)):
        problems.append("contains non-finite values")
    if np.max(np.abs(y)) > 1.0:
        problems.append("amplitude exceeds +-1")
    return problems


# --------------------------------------------------------------------------
# Metrics and I/O
# --------------------------------------------------------------------------
def snr_db(clean, est):
    return 10 * np.log10(np.sum(clean ** 2) / (np.sum((clean - est) ** 2) + 1e-20))


def read_wav(path):
    fs, x = wavfile.read(path)
    if x.dtype.kind in "iu":
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, fs


def find_clean(mix_path):
    folder, base = os.path.split(mix_path)
    tag = re.sub(r"mix(ture)?", "", base, flags=re.I)
    cands = [f for f in glob.glob(os.path.join(folder, "*.wav"))
             if "clean" in os.path.basename(f).lower()]
    exact = [f for f in cands if re.sub("clean", "", os.path.basename(f), flags=re.I) == tag]
    return (exact or cands or [None])[0]


def find_mixtures(path):
    if os.path.isfile(path):
        return [path]
    return sorted(glob.glob(os.path.join(path, "**", "*mix*.wav"), recursive=True))


# --------------------------------------------------------------------------
# Plot: spectrograms
# --------------------------------------------------------------------------
def plot_spectrograms(name, mix, out, clean, snr_txt, png, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("Mixture (input)", mix), ("Filtered output", out)]
    if clean is not None:
        panels.append(("Clean (reference)", clean))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.2), sharey=True)
    for ax, (title, sig) in zip(np.atleast_1d(axes), panels):
        ax.specgram(sig, NFFT=512, Fs=FS, noverlap=384, cmap="magma", vmin=-120, vmax=-20)
        ax.set_title(title)
        ax.set_xlabel("time (s)")
    np.atleast_1d(axes)[0].set_ylabel("frequency (Hz)")
    fig.suptitle(f"{name}   {snr_txt}")
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------
# Command line driver
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=".", help="mixture .wav or a folder containing them")
    ap.add_argument("--clean", help="clean.wav (single-file mode only)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    files = find_mixtures(a.path)
    if not files:
        raise SystemExit("No mixture.wav files found in " + a.path)

    base_dir = a.path if os.path.isdir(a.path) else (os.path.dirname(a.path) or ".")
    rows = []
    for mp in files:
        name = os.path.splitext(os.path.relpath(mp, base_dir))[0].replace(os.sep, "_")
        mix, fs = read_wav(mp)
        if fs != FS:
            print(f"[warn] {name}: sample rate {fs} != {FS}")

        t0 = time.perf_counter()
        y = recover(mix)
        latency_ms = (time.perf_counter() - t0) * 1000
        rtf = (latency_ms / 1000) / (len(mix) / FS)

        problems = validate_output(y, len(mix))
        if len(mix) != N_SAMPLES:
            problems.append(f"input has {len(mix)} samples, spec says {N_SAMPLES}")

        cp = a.clean if (a.clean and len(files) == 1) else find_clean(mp)
        clean = None
        if cp:
            clean, _ = read_wav(cp)
            if len(clean) != len(mix):
                clean = None

        if clean is not None:
            s_in, s_out = snr_db(clean, mix), snr_db(clean, y)
            gain = s_out - s_in
            snr_txt = f"SNR {s_in:.2f} -> {s_out:.2f} dB  (improvement {gain:+.2f} dB)"
        else:
            s_in = s_out = gain = float("nan")
            snr_txt = "SNR n/a (no clean file found)"

        wavfile.write(os.path.join(a.out, f"{name}_filtered.wav"), FS, y)
        plot_spectrograms(name, mix, y, clean, snr_txt, os.path.join(a.out, f"{name}_spectrogram.png"), a.show)

        print(f"{name}: {snr_txt} | latency {latency_ms:.0f} ms (RTF {rtf:.3f}) | "
              f"output {y.shape}, {y.dtype}, finite={bool(np.all(np.isfinite(y)))}"
              + (f" | PROBLEMS: {problems}" if problems else " | spec check OK"))
        rows.append([name, f"{s_in:.3f}", f"{s_out:.3f}", f"{gain:.3f}", f"{latency_ms:.1f}"])

    with open(os.path.join(a.out, "validation_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["datapoint", "snr_before_db", "snr_after_db", "snr_improvement_db", "latency_ms"])
        w.writerows(rows)

    gains = [float(r[3]) for r in rows if r[3] != "nan"]
    lats = [float(r[4]) for r in rows]
    if gains:
        print(f"\nSNR improvement: mean {np.mean(gains):.2f} | min {np.min(gains):.2f} | max {np.max(gains):.2f} dB")
    print(f"Latency: mean {np.mean(lats):.0f} ms | max {np.max(lats):.0f} ms")
    print("Saved filtered wavs, spectrograms and validation_results.csv in", a.out)


if __name__ == "__main__":
    main()
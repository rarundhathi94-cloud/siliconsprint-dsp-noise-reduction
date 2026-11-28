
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
    est = est * 2.5  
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



from scipy.signal import coherence

C_NFFT = 64        
C_HOP = 32
TAPS = 3
LAMBDA = 0.99
LEAD = 64             
POST_MODE = "tonal"     
WIENER_FLOOR = 0.12   
ROBUST_CLIP = 1e9      
PASSES = 1        


def shift_signal(r, s):
    
    out = np.zeros_like(r)
    if s == 0:
        return r.copy()
    if s > 0:
        out[s:] = r[:-s]
    else:
        out[:s] = r[-s:]
    return out


def estimate_delay(x, r, max_lag=2000, min_conf=8.0):
  
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    Xf = np.fft.rfft(x - x.mean(), nfft)
    Rf = np.fft.rfft(r - r.mean(), nfft)
    cs = Xf * np.conj(Rf)
    cs /= (np.abs(cs) + 1e-12)
    cc = np.abs(np.fft.irfft(cs, nfft))
    win = np.concatenate([cc[-max_lag:], cc[:max_lag + 1]])
    k = int(np.argmax(win))
    if win[k] / (np.median(win) + 1e-12) < min_conf:
        return 0
    return k - max_lag


def reference_is_related(x, r, thr=0.05):
    _, coh = coherence(x, r, fs=FS, nperseg=1024)
    return np.percentile(coh, 95) >= thr


def subband_rls(X, R, taps=TAPS, lam=LAMBDA, clip=ROBUST_CLIP, passes=PASSES):

    F, T = X.shape
    w = np.zeros((F, taps), dtype=complex)
    P = np.tile(np.eye(taps, dtype=complex) * 100.0, (F, 1, 1))
    ref_pow = np.mean(np.abs(R) ** 2, axis=1) + 1e-20
    for ps in range(passes):
        U = np.zeros((F, taps), dtype=complex)
        sig2 = None
        E = np.empty_like(X)
        for t in range(T):
            U = np.concatenate([R[:, t:t + 1], U[:, :-1]], axis=1)
            Pu = np.einsum("fkj,fj->fk", P, U)
            denom = lam + np.real(np.sum(np.conj(U) * Pu, axis=1))
            kg = Pu / denom[:, None]
            e = X[:, t] - np.sum(np.conj(w) * U, axis=1)
            E[:, t] = e
            a2 = np.abs(e) ** 2
            sig2 = a2.copy() if sig2 is None else np.where(a2 < sig2, 0.9 * sig2 + 0.1 * a2, sig2 * 1.02)
            lim = clip * np.sqrt(sig2 + 1e-20)
            e_u = e * np.minimum(1.0, lim / (np.abs(e) + 1e-20))
            active = (np.sum(np.abs(U) ** 2, axis=1) > 1e-4 * ref_pow * taps)
            w = w + np.where(active[:, None], kg * np.conj(e_u)[:, None], 0)
            uHP = np.einsum("fk,fkj->fj", np.conj(U), P)
            Pn = (P - np.einsum("fk,fj->fkj", kg, uHP)) / lam
            Pn = 0.5 * (Pn + np.conj(np.transpose(Pn, (0, 2, 1))))
            P = np.where(active[:, None, None], Pn, P)
            tr = np.real(np.trace(P, axis1=1, axis2=2))
            P = np.where((tr > 1e4)[:, None, None], P * (1e4 / np.maximum(tr, 1e-12))[:, None, None], P)
    return E


def phase1_core(x, wiener=True, tonal=True, floor=0.12):
    
    n_in = len(x)
    _, _, X = stft(x, fs=FS, window="hann", nperseg=NFFT, noverlap=NFFT - HOP)
    if tonal:
        X = X * tonal_gain(np.abs(X))
    if wiener:
        X = X * wiener_gain(X, noise_psd(np.abs(X) ** 2), floor=floor)
    _, y = istft(X, fs=FS, window="hann", nperseg=NFFT, noverlap=NFFT - HOP)
    return y[:n_in] if len(y) >= n_in else np.pad(y, (0, n_in - len(y)))


def residual_noise_fraction(x):

    _, _, X = stft(x, fs=FS, window="hann", nperseg=NFFT, noverlap=NFFT - HOP)
    P = np.abs(X) ** 2
    return float(np.sum(noise_psd(P)) / (np.sum(P) + 1e-20))


def finalize(y, n_in):
    y = y[:n_in] if len(y) >= n_in else np.pad(y, (0, n_in - len(y)))
    return np.clip(np.nan_to_num(y), -1.0, 1.0).astype(np.float32)


def recover_phase1(mixture):
    x = np.nan_to_num(np.asarray(mixture, dtype=np.float64).ravel())
    x, _ = remove_impulses(x)
    return finalize(phase1_core(x), len(x))


def recover(mixture, reference=None):

    x = np.nan_to_num(np.asarray(mixture, dtype=np.float64).ravel())
    n_in = len(x)
    if reference is None:
        return recover_phase1(x)
    r = np.nan_to_num(np.asarray(reference, dtype=np.float64).ravel())
    if len(r) != n_in:
        r = r[:n_in] if len(r) > n_in else np.pad(r, (0, n_in - len(r)))
    if np.std(r) < 1e-8 or not reference_is_related(x, r):
        return recover_phase1(x)

    gx = np.std(x) + 1e-12
    gr = np.std(r) + 1e-12
    xn, rn = x / gx, r / gr

    lag = estimate_delay(xn, rn)
    ra = shift_signal(rn, lag - LEAD)

    _, _, X = stft(xn, fs=FS, window="hann", nperseg=C_NFFT, noverlap=C_NFFT - C_HOP)
    _, _, R = stft(ra, fs=FS, window="hann", nperseg=C_NFFT, noverlap=C_NFFT - C_HOP)
    E = subband_rls(X, R, taps=TAPS, lam=LAMBDA, clip=ROBUST_CLIP, passes=PASSES)
    _, e = istft(E, fs=FS, window="hann", nperseg=C_NFFT, noverlap=C_NFFT - C_HOP)
    e = e[:n_in] if len(e) >= n_in else np.pad(e, (0, n_in - len(e)))

   
    if POST_MODE == "none":
        y = e
    else:
        y = phase1_core(e, wiener=POST_MODE in ("wiener", "both"),
                        tonal=POST_MODE in ("tonal", "both"), floor=WIENER_FLOOR)
    return finalize(y * gx, n_in)


solve = process = recover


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


def find_mixtures(path):
    if os.path.isfile(path):
        return [path]
    found = glob.glob(os.path.join(path, "**", "*mix*.wav"), recursive=True)
    
    return sorted(f for f in found if "filtered" not in os.path.basename(f).lower())


def find_sibling(mix_path, keys, exclude=()):
    folder, base = os.path.split(mix_path)
    tag = re.sub(r"mix(ture)?", "", base, flags=re.I)
    cands = [f for f in glob.glob(os.path.join(folder, "*.wav"))
             if any(k in os.path.basename(f).lower() for k in keys)
             and not any(e in os.path.basename(f).lower() for e in exclude)]
    exact = [f for f in cands
             if re.sub("|".join(keys), "", os.path.basename(f), flags=re.I) == tag]
    return (exact or cands or [None])[0]


def plot_spectrograms(name, panels, snr_txt, png, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.2), sharey=True)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=".", help="mixture .wav or a folder of cases")
    ap.add_argument("--out", default="results_phase2")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = find_mixtures(a.path)
    if not files:
        raise SystemExit("No mixture .wav files found in " + a.path)
    base_dir = a.path if os.path.isdir(a.path) else (os.path.dirname(a.path) or ".")

    rows = []
    for mp in files:
        name = os.path.splitext(os.path.relpath(mp, base_dir))[0].replace(os.sep, "_")
        mix, _ = read_wav(mp)
        rp = find_sibling(mp, ["ref", "noise"], exclude=("clean",))
        cp = find_sibling(mp, ["clean"])
        ref = read_wav(rp)[0] if rp else None
        clean = read_wav(cp)[0] if cp else None
        if clean is not None and len(clean) != len(mix):
            clean = None
        if ref is None:
            print(f"[warn] {name}: no reference file found - using blind Phase 1 fallback")

        t0 = time.perf_counter()
        y = recover(mix, ref)
        lat = (time.perf_counter() - t0) * 1000
        y1 = recover_phase1(mix)  # blind baseline for comparison

        problems = validate_output(y, len(mix))
        if len(mix) != N_SAMPLES:
            problems.append(f"input has {len(mix)} samples, spec says {N_SAMPLES}")

        if clean is not None:
            s_in, s_out, s_p1 = snr_db(clean, mix), snr_db(clean, y), snr_db(clean, y1)
            gain, gain_p1 = s_out - s_in, s_p1 - s_in
            txt = (f"SNR {s_in:.2f} -> {s_out:.2f} dB (improvement {gain:+.2f} dB; "
                   f"Phase-1-only would give {gain_p1:+.2f})")
        else:
            s_in = s_out = gain = gain_p1 = float("nan")
            txt = "SNR n/a (no clean file found)"

        wavfile.write(os.path.join(a.out, f"{name}_filtered.wav"), FS, y)
        panels = [("Mixture", mix)]
        if ref is not None:
            panels.append(("Reference", ref))
        panels.append(("Filtered output", y))
        if clean is not None:
            panels.append(("Clean", clean))
        plot_spectrograms(name, panels, txt, os.path.join(a.out, f"{name}_spectrogram.png"), a.show)

        print(f"{name}: {txt} | latency {lat:.0f} ms | output {y.shape}, {y.dtype}, "
              f"finite={bool(np.all(np.isfinite(y)))}"
              + (f" | PROBLEMS: {problems}" if problems else " | spec check OK"))
        rows.append([name, f"{s_in:.3f}", f"{s_out:.3f}", f"{gain:.3f}", f"{gain_p1:.3f}", f"{lat:.1f}"])

    with open(os.path.join(a.out, "validation_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["datapoint", "snr_before_db", "snr_after_db", "snr_improvement_db",
                    "phase1_only_improvement_db", "latency_ms"])
        w.writerows(rows)
    g = [float(r[3]) for r in rows if r[3] != "nan"]
    if g:
        print(f"\nSNR improvement: mean {np.mean(g):.2f} | min {np.min(g):.2f} | max {np.max(g):.2f} dB")
    print("Latency: mean %.0f ms" % np.mean([float(r[5]) for r in rows]))
    print("Saved outputs in", a.out)


if __name__ == "__main__":
    main()
"""
Full-trace simulator: firmware execution -> complete synthetic power trace (all AES rounds)
including data-dependent (key) leakage.

    trace(t) = shared(t) + data(t) + noise(t)

  timing   every executed instruction at  off + spc * start_cycle  (emulator cycles, ONE
           uniform clock; spc = round period / emulated cycles per round), no warping.
  shared   the waveform common to all plaintexts: per-instruction-group pulse shapes plus
           pipeline context (previous-class -> class pairs) and a per-cycle clock pulse.
           Fitted on the round-1 MEAN trace (see scripts/timing/full_trace_model_v2.py).
  data     per-trace deviation of switching features (register HD, memory data HW/HD,
           address HD, interaction; one set per instruction class) from their average over
           plaintexts, each with its own pulse shape. Fitted on individual round-1 traces.
  noise    Gaussian, coloured like the measured residual noise.

All kernels are expanded in a smooth triangle basis. Coordinates: overview_trace samples
(the 10k dataset is the window starting at sample 10000).
"""
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import oaconvolve

from framework.waveform.trace_synthesizer import (
    instruction_class, split_data_features, DATA_FEATURES, INSTRUCTION_CLASSES,
)

DATASET_OFFSET = 10000          # dataset sample 0 == overview sample 10000
FIRST_SBOX_OVERVIEW = 12286     # first round-1 S-box lookup (measured CPA peak + offset)
ROUND_PERIOD = 16608            # samples per AES round (overview autocorrelation)
CYCLES_PER_ROUND = 1063         # emulated cycles per round of the device build


# ----------------------------------------------------------------------------- helpers
def stamp(n: int, pos: np.ndarray, vals: Optional[np.ndarray] = None) -> np.ndarray:
    """Impulse train of length n, fractional positions split over two samples."""
    x = np.zeros(n)
    pos = np.asarray(pos, float)
    v = np.ones(len(pos)) if vals is None else np.asarray(vals, float)
    fl = np.floor(pos).astype(int); fr = pos - fl
    for p, w in ((fl, v * (1 - fr)), (fl + 1, v * fr)):
        ok = (p >= 0) & (p < n)
        np.add.at(x, p[ok], w[ok])
    return x


def tri_basis(lag_lo: int, lag_hi: int, step: int):
    lags = np.arange(lag_lo, lag_hi + 1)
    centers = np.arange(lag_lo, lag_hi + 1, step)
    return lags, np.maximum(0, 1 - np.abs(lags[:, None] - centers[None, :]) / step)


def conv_lag(train: np.ndarray, kernel: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """y[t] = sum_L kernel[L - lags[0]] * train[t - L]."""
    n = len(train)
    full = oaconvolve(train, kernel)
    return full[-lags[0]: -lags[0] + n] if lags[0] < 0 else np.r_[np.zeros(lags[0]), full][:n]


def ridge(XtX: np.ndarray, Xty: np.ndarray, alpha: float) -> np.ndarray:
    lam = alpha * np.trace(XtX) / len(XtX)
    return np.linalg.solve(XtX + lam * np.eye(len(XtX)), Xty)


def shared_group(e: Dict) -> str:
    m = e["mnemonic"].split(".")[0]
    cls = instruction_class(e)
    if cls in ("load_ram", "load_flash", "store", "branch_taken", "branch_not_taken"):
        return f"{m}@{cls}"
    return m


def base_switching(log: List[Dict]) -> np.ndarray:
    """(E, 5) reg_hd, mem_data_hw, mem_data_hd, mem_addr_hd, interaction per event."""
    return np.array([(e["simulated_reg_hd"], e["simulated_mem_data_hw"], e["simulated_mem_data_hd"],
                      e["simulated_mem_addr_hd"], e["simulated_mem_data_hw"] * e["simulated_reg_hd"])
                     for e in log], float)


# ----------------------------------------------------------------------------- simulator
class FullTraceSimulator:
    def __init__(self, ref_log: List[Dict], first_sbox_cycle: float, shift: float = -2.0,
                 shared_lags=(-10, 150, 4), data_lags=(-10, 150, 8), min_count: int = 20):
        """ref_log: one execution log (timing and instruction sequence are data-independent)."""
        self.ref_log = ref_log
        self.spc = ROUND_PERIOD / CYCLES_PER_ROUND
        self.off = FIRST_SBOX_OVERVIEW - self.spc * first_sbox_cycle + shift
        self.starts = np.array([e["start_cycle"] for e in ref_log], float)
        self.pos = self.off + self.spc * self.starts
        self.n_cycles = int(ref_log[-1]["cumulative_cycle"])
        self.classes = [instruction_class(e) for e in ref_log]
        self.groups_ev = np.array([shared_group(e) for e in ref_log])
        self.shared_lags, self.shared_B = tri_basis(*shared_lags)
        self.data_lags, self.data_B = tri_basis(*data_lags)
        self.min_count = min_count
        self.n_total = int(np.ceil(self.off + self.spc * self.n_cycles)) + 400
        self.shared_w = None; self.shared_trains = None
        self.data_w = None; self.feat_mean = None
        self.noise_std = None; self.noise_kernel = None

    # ---------------------------------------------------------------- shared waveform
    def _shared_trains(self, n: int, fit_win) -> Dict[str, np.ndarray]:
        in_win = (self.pos >= fit_win[0]) & (self.pos < fit_win[1])
        u, cnt = np.unique(self.groups_ev[in_win], return_counts=True)
        groups = sorted(u[cnt >= self.min_count].tolist())
        trains = {"clock": stamp(n, self.off + self.spc * np.arange(self.n_cycles))}
        for k in groups:
            trains[k] = stamp(n, self.pos[self.groups_ev == k])
        rest = ~np.isin(self.groups_ev, groups)
        if rest.any():
            trains["other"] = stamp(n, self.pos[rest])
        cls = np.array(self.classes)
        pair = np.array([f"{a}>{b}" for a, b in zip(np.concatenate([["start"], cls[:-1]]), cls)])
        up, pc = np.unique(pair[in_win], return_counts=True)
        for p in up[pc >= self.min_count]:
            trains["ctx:" + p] = stamp(n, self.pos[pair == p])
        return trains

    def fit_shared(self, mean_overview: np.ndarray, fit_win, alpha: float = 0.1):
        """mean_overview: measured mean trace placed in overview coordinates (n_total long)."""
        lo, hi = fit_win
        trains = self._shared_trains(self.n_total, fit_win)
        cols = [np.ones((hi - lo, 1))]
        for tr in trains.values():
            cols.append(np.stack([conv_lag(tr, self.shared_B[:, j], self.shared_lags)[lo:hi]
                                  for j in range(self.shared_B.shape[1])], 1))
        X = np.hstack(cols)
        self.shared_w = ridge(X.T @ X, X.T @ mean_overview[lo:hi], alpha)
        self.shared_trains = trains
        return self

    def shared(self) -> np.ndarray:
        nb = self.shared_B.shape[1]
        out = np.full(self.n_total, self.shared_w[0])
        for i, tr in enumerate(self.shared_trains.values()):
            out += conv_lag(tr, self.shared_B @ self.shared_w[1 + i * nb: 1 + (i + 1) * nb], self.shared_lags)
        return out

    # ---------------------------------------------------------------- data leakage
    def deviations(self, base: np.ndarray) -> np.ndarray:
        """(E, 5) switching values of one trace -> (E, n_data_features) deviations from the mean."""
        return split_data_features(self.classes, base - self.feat_mean)

    def _data_columns(self, dev: np.ndarray, lo: int, hi: int) -> np.ndarray:
        nb = self.data_B.shape[1]
        X = np.zeros((hi - lo, len(DATA_FEATURES) * nb))
        L0, L1 = int(self.data_lags[0]), int(self.data_lags[-1])
        M = L1 + 2                                   # events up to M samples before lo still reach lo
        origin = lo - M                              # local index 0 == global sample `origin`
        m = (hi - lo) + M + (-L0) + 2
        sel = (self.pos >= lo - L1 - 1) & (self.pos < hi - L0 + 1)
        p = self.pos[sel] - origin
        for d in np.flatnonzero(np.any(dev[sel] != 0, axis=0)):
            tr = stamp(m, p, dev[sel, d])
            for j in range(nb):
                X[:, d * nb + j] = conv_lag(tr, self.data_B[:, j], self.data_lags)[M:M + hi - lo]
        return X

    def fit_data(self, bases: Sequence[np.ndarray], residuals: np.ndarray, fit_mask: np.ndarray,
                 lo: int, hi: int, alpha: float = 1e-2, feat_mean: Optional[np.ndarray] = None):
        """bases: per-trace (E,5) switching values; residuals: (N, hi-lo) measured trace - mean
        (overview coordinates lo..hi); fit_mask: (hi-lo,) samples used for fitting."""
        self.feat_mean = np.mean(bases, axis=0) if feat_mean is None else feat_mean
        k = len(DATA_FEATURES) * self.data_B.shape[1]
        XtX = np.zeros((k, k)); Xty = np.zeros(k)
        for b, r in zip(bases, residuals):
            X = self._data_columns(self.deviations(b), lo, hi)[fit_mask]
            XtX += X.T @ X; Xty += X.T @ r[fit_mask]
        used = np.diag(XtX) > 0
        w = np.zeros(k)
        w[used] = ridge(XtX[np.ix_(used, used)], Xty[used], alpha)
        self.data_w = w
        return self

    def data(self, base: np.ndarray, lo: int = 0, hi: Optional[int] = None) -> np.ndarray:
        hi = self.n_total if hi is None else hi
        return self._data_columns(self.deviations(base), lo, hi) @ self.data_w

    # ---------------------------------------------------------------- noise
    def fit_noise(self, residuals: np.ndarray, n_fft: int = 512, taps: int = 129):
        segs = [r[s:s + n_fft] for r in residuals for s in range(0, len(r) - n_fft + 1, n_fft // 2)]
        win = np.hanning(n_fft)
        psd = np.mean([np.abs(np.fft.rfft((x - x.mean()) * win)) ** 2 for x in segs], axis=0)
        kern = np.fft.fftshift(np.fft.irfft(np.sqrt(psd), n_fft))
        kern = kern[n_fft // 2 - taps // 2: n_fft // 2 + taps // 2 + 1] * np.hanning(taps + 2)[1:-1]
        self.noise_kernel = kern / np.sqrt(np.sum(kern ** 2))
        self.noise_std = float(np.std(residuals))
        return self

    def noise(self, n: int, rng: np.random.Generator) -> np.ndarray:
        white = rng.normal(0, 1, n + len(self.noise_kernel) - 1)
        return oaconvolve(white, self.noise_kernel, mode="valid")[:n] * self.noise_std

    # ---------------------------------------------------------------- generation
    def synthesize(self, base: np.ndarray, lo: int = 0, hi: Optional[int] = None, noise: bool = True,
                   rng: Optional[np.random.Generator] = None, shared: Optional[np.ndarray] = None) -> np.ndarray:
        hi = self.n_total if hi is None else hi
        sh = self.shared() if shared is None else shared
        out = sh[lo:hi] + self.data(base, lo, hi)
        if noise:
            out = out + self.noise(hi - lo, rng or np.random.default_rng())
        return out

    # ---------------------------------------------------------------- persistence
    def save(self, path: str, meta: Dict):
        import json
        np.savez(path, shared_w=self.shared_w, data_w=self.data_w, feat_mean=self.feat_mean,
                 noise_kernel=self.noise_kernel, noise_std=self.noise_std, off=self.off, spc=self.spc,
                 shared_train_names=np.array(list(self.shared_trains)), meta=json.dumps(meta))

"""
Instruction-level power-trace synthesizer fitted to measured traces.

Each executed instruction of the real firmware sits at a known (sub-sample) position.
A synthetic trace is the sum of pulses emitted by those events; the pulse shape of every
feature is learned from measured traces (ridge-regularised least squares):

    y_i(t) =  c + sum_cycles h_clk(t - s_c) + sum_events sum_k  fbar_k(e) h_k(t - s_e)   (shared waveform)
              + sum_events sum_d (f_d,i(e) - fbar_d(e)) g_d(t - s_e)                     (data leakage)
              + noise_i(t)

  - shared waveform: instruction class + plaintext-averaged features (FEATURES), same for all traces.
  - data leakage: each trace's deviation of its switching features from the average, with a
    SEPARATE pulse per (feature, instruction class) (DATA_FEATURES), e.g. the Hamming weight of
    a value read from flash leaks differently from the same value written by a store.
  - noise: Gaussian with the residual std of the training traces.

Event positions are fractional (21.25 samples/cycle): each impulse is split linearly between
the two neighbouring samples.
"""
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp

FLASH_END = 0x20000000  # addresses below this are flash (code, literal pools, S-box table)

INSTRUCTION_CLASSES = ["alu", "load_ram", "load_flash", "store", "branch_taken",
                       "branch_not_taken", "multi_transfer"]
MEMORY_CLASSES = ["load_ram", "load_flash", "store", "multi_transfer"]
BASE_DATA_FEATURES = ["reg_hd", "mem_data_hw", "mem_data_hd", "mem_addr_hd", "interaction"]

PREV_CLASSES = [f"prev_{c}" for c in INSTRUCTION_CLASSES]
NEXT_CLASSES = [f"next_{c}" for c in INSTRUCTION_CLASSES]
PIPELINE_FEATURES = INSTRUCTION_CLASSES + PREV_CLASSES + NEXT_CLASSES + ["opcode_hd"] + BASE_DATA_FEATURES

# Shared-waveform features: one-hot class + switching features.
FEATURES = INSTRUCTION_CLASSES + BASE_DATA_FEATURES
# Data-leakage features: switching feature x instruction class (memory features only exist
# for memory-accessing classes).
DATA_FEATURES = ([f"reg_hd@{c}" for c in INSTRUCTION_CLASSES] +
                 [f"{b}@{c}" for b in BASE_DATA_FEATURES[1:] for c in MEMORY_CLASSES])
_DATA_INDEX = {name: i for i, name in enumerate(DATA_FEATURES)}


def instruction_class(evt: Dict[str, Any]) -> str:
    m = evt["mnemonic"].split(".")[0]
    if m in ("push", "pop") or m.startswith(("ldm", "stm")):
        return "multi_transfer"
    if m.startswith("ldr"):
        reads = [me for me in evt["mem_events"] if me["access"] == "READ"]
        return "load_flash" if reads and reads[0]["address"] < FLASH_END else "load_ram"
    if m.startswith("str"):
        return "store"
    if m.startswith("b") and m not in ("bics",):
        return "branch_taken" if evt.get("branch_taken", True) else "branch_not_taken"
    return "alu"


def event_features(log: List[Dict[str, Any]], pipeline_context: bool = False) -> np.ndarray:
    """Feature matrix of an execution log. When pipeline_context=True, includes prev/next instruction."""
    features_list = PIPELINE_FEATURES if pipeline_context else FEATURES
    out = np.zeros((len(log), len(features_list)), dtype=np.float64)
    n_cls = len(INSTRUCTION_CLASSES)
    if not pipeline_context:
        for i, e in enumerate(log):
            out[i, INSTRUCTION_CLASSES.index(instruction_class(e))] = 1.0
            reg_hd = float(e["simulated_reg_hd"])
            data_hw = float(e["simulated_mem_data_hw"])
            out[i, n_cls:] = (reg_hd, data_hw, float(e["simulated_mem_data_hd"]),
                              float(e["simulated_mem_addr_hd"]), data_hw * reg_hd)
    else:
        for i, e in enumerate(log):
            out[i, INSTRUCTION_CLASSES.index(instruction_class(e))] = 1.0
            if i > 0:
                out[i, n_cls + INSTRUCTION_CLASSES.index(instruction_class(log[i - 1]))] = 1.0
                c1 = e.get("code_bytes", b"")
                c0 = log[i - 1].get("code_bytes", b"")
                op_hd = sum(bin(b1 ^ b2).count("1") for b1, b2 in zip(c1, c0)) if c1 and c0 else 0.0
                out[i, 3 * n_cls] = float(op_hd)
            if i < len(log) - 1:
                out[i, 2 * n_cls + INSTRUCTION_CLASSES.index(instruction_class(log[i + 1]))] = 1.0
            reg_hd = float(e["simulated_reg_hd"])
            data_hw = float(e["simulated_mem_data_hw"])
            out[i, 3 * n_cls + 1:] = (reg_hd, data_hw, float(e["simulated_mem_data_hd"]),
                                      float(e["simulated_mem_addr_hd"]), data_hw * reg_hd)
    return out


def split_data_features(classes: Sequence[str], base_values: np.ndarray) -> np.ndarray:
    """(E, len(BASE_DATA_FEATURES)) switching values -> (E, len(DATA_FEATURES)) per-class columns."""
    out = np.zeros((len(classes), len(DATA_FEATURES)), dtype=np.float64)
    for e, c in enumerate(classes):
        out[e, _DATA_INDEX[f"reg_hd@{c}"]] = base_values[e, 0]
        if c in MEMORY_CLASSES:
            for j, b in enumerate(BASE_DATA_FEATURES[1:], start=1):
                out[e, _DATA_INDEX[f"{b}@{c}"]] = base_values[e, j]
    return out


BASE_IDX = [FEATURES.index(f) for f in BASE_DATA_FEATURES]


def fractional_impulses(positions: np.ndarray, values: np.ndarray):
    """Split impulses at fractional positions over floor/ceil samples -> (int positions, values)."""
    fl = np.floor(positions).astype(np.int64)
    fr = positions - fl
    return (np.concatenate([fl, fl + 1]),
            np.concatenate([values * (1.0 - fr)[:, None], values * fr[:, None]]))


class InstructionTraceSynthesizer:
    def __init__(self, n_samples: int = 15000, lag_min: int = -22, lag_max: int = 86,
                 ridge_alpha: float = 1e-3, pipeline_context: bool = False):
        self.n_samples = n_samples
        self.lags = np.arange(lag_min, lag_max)
        self.ridge_alpha = ridge_alpha
        self.pipeline_context = pipeline_context
        self.features_list = PIPELINE_FEATURES if pipeline_context else FEATURES
        self.base_idx = [self.features_list.index(f) for f in BASE_DATA_FEATURES]
        self.fitted = False

    # ------------------------------------------------------------------ helpers
    def _design(self, positions: np.ndarray, values: np.ndarray) -> sp.csr_matrix:
        """Sparse (n_samples, K*L) matrix: column (k, lag) holds values[:, k] at position+lag."""
        pos, vals_ = fractional_impulses(np.asarray(positions, float), values)
        E2, K = vals_.shape
        L = len(self.lags)
        rows = (pos[:, None, None] + self.lags[None, None, :]).repeat(K, axis=1)  # E2,K,L
        cols = (np.arange(K)[None, :, None] * L + np.arange(L)[None, None, :]).repeat(E2, axis=0)
        vals = np.broadcast_to(vals_[:, :, None], (E2, K, L))
        ok = (rows >= 0) & (rows < self.n_samples) & (vals != 0)
        return sp.csr_matrix((vals[ok], (rows[ok], cols[ok])), shape=(self.n_samples, K * L))

    def _ridge(self, DtD: np.ndarray, Dty: np.ndarray, n_free: int = 0) -> np.ndarray:
        diag = np.diag(DtD)
        lam = self.ridge_alpha * np.mean(diag[diag > 0]) if np.any(diag > 0) else self.ridge_alpha
        reg = np.full(DtD.shape[0], lam)
        if n_free:
            reg[:n_free] = 0.0  # do not shrink intercept
        return np.linalg.solve(DtD + np.diag(reg), Dty)

    @staticmethod
    def _positions_from_log(log):
        # Event sample positions (which may be a non-uniform, piecewise-warped mapping of
        # start_cycle -> sample). The clock grid (one tick per cycle) is obtained by
        # interpolating the same cycle->sample mapping, so it follows any timing warp.
        # For a uniform mapping (sample = offset + cycle*spc) this reproduces the old grid.
        cyc = np.array([e["start_cycle"] for e in log], dtype=float)
        pos = np.array([e["sample"] for e in log], dtype=float)
        cycles = np.arange(cyc[0], log[-1]["cumulative_cycle"])
        return pos, np.interp(cycles, cyc, pos)

    def _data_deviation(self, log) -> np.ndarray:
        dev = event_features(log, self.pipeline_context)[:, self.base_idx] - self.F_mean[:, self.base_idx]
        return split_data_features(self.classes, dev) / self.data_scale

    # ------------------------------------------------------------------ fitting
    def fit(self, logs: Sequence[List[Dict[str, Any]]], traces: np.ndarray, mean_trace: np.ndarray,
             mean_fit_mask: Optional[np.ndarray] = None,
             data_fit_mask: Optional[np.ndarray] = None) -> "InstructionTraceSynthesizer":
        """
        logs:          execution logs of the training plaintexts
        traces:        (N, n_samples) measured training traces for those plaintexts
        mean_trace:    measured mean trace of the training partition
        mean_fit_mask: samples used to fit the shared waveform (default: all)
        data_fit_mask: samples used to fit the data-leakage pulses (default: all)
        """
        self.positions, self.clock_positions = self._positions_from_log(logs[0])
        self.classes = [instruction_class(e) for e in logs[0]]
        F = np.stack([event_features(l, self.pipeline_context) for l in logs])                 # N, E, K
        if F.shape[1] != len(self.positions):
            raise ValueError("execution logs differ in length - timing is not data-independent")
        self.F_mean = F.mean(axis=0)

        # Feature scaling so the ridge penalty treats features evenly.
        self.mean_scale = np.where(self.F_mean.std(0) > 0, self.F_mean.std(0), 1.0)
        dev = np.stack([split_data_features(self.classes, F[i][:, self.base_idx] - self.F_mean[:, self.base_idx])
                        for i in range(len(logs))])                      # N, E, D
        sd = dev.std(axis=(0, 1))
        self.data_scale = np.where(sd > 0, sd, 1.0)

        # 1. Shared waveform on the training mean trace.
        mask = np.ones(self.n_samples, bool) if mean_fit_mask is None else mean_fit_mask
        D = self._mean_design().tocsr()[mask]
        self.w_mean = self._ridge((D.T @ D).toarray(), D.T @ mean_trace[mask], n_free=1)

        # 2. Data-leakage pulses on per-trace residuals (normal equations accumulated per trace).
        dmask = np.ones(self.n_samples, bool) if data_fit_mask is None else data_fit_mask
        P = len(DATA_FEATURES) * len(self.lags)
        DtD, Dty = sp.csr_matrix((P, P)), np.zeros(P)
        designs = []
        for i in range(len(logs)):
            Di = self._design(self.positions, dev[i] / self.data_scale)
            designs.append(Di)
            Dm = Di[dmask]
            DtD = DtD + Dm.T @ Dm
            Dty += Dm.T @ (traces[i] - mean_trace)[dmask]
        self.w_data = self._ridge(DtD.toarray(), Dty)

        # 3. Noise model: per-sample residual std after the data model.
        resid = np.stack([traces[i] - mean_trace - designs[i] @ self.w_data for i in range(len(logs))])
        self.noise_std = resid.std(axis=0)
        self.fitted = True
        return self

    def _mean_design(self) -> sp.csr_matrix:
        intercept = sp.csr_matrix(np.ones((self.n_samples, 1)))
        clock = self._design(self.clock_positions, np.ones((len(self.clock_positions), 1)))
        events = self._design(self.positions, self.F_mean / self.mean_scale)
        return sp.hstack([intercept, clock, events]).tocsr()

    # ------------------------------------------------------------------ prediction
    def predict_mean(self) -> np.ndarray:
        """Shared waveform (same for all traces)."""
        return self._mean_design() @ self.w_mean

    def predict_data(self, log: List[Dict[str, Any]]) -> np.ndarray:
        """Plaintext-dependent deviation predicted for one execution log."""
        return self._design(self.positions, self._data_deviation(log)) @ self.w_data

    def synthesize(self, log: List[Dict[str, Any]], noise: bool = False,
                   rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Full synthetic trace for one execution log (optionally with measured-level noise)."""
        y = self.predict_mean() + self.predict_data(log)
        if noise:
            rng = rng or np.random.default_rng()
            y = y + rng.normal(0.0, 1.0, self.n_samples) * self.noise_std
        return y

    def pulse_shapes(self) -> Dict[str, np.ndarray]:
        """Learned data-leakage pulse per (feature@class), in V per unit feature."""
        L = len(self.lags)
        return {f: self.w_data[i * L:(i + 1) * L] / self.data_scale[i] for i, f in enumerate(DATA_FEATURES)}

"""
Data-dependent (key) leakage model with per-mnemonic pulse shapes, fitted efficiently.

    data_i(t) = sum_e sum_f  d_{i,e,f} * k_{g(e),f}(t - p_e)

  e   executed instruction (fixed position p_e: timing is data-independent)
  f   switching feature of that instruction (register HD, HW of written register value,
      memory data HW / HD, address HD), as deviation d from its mean over plaintexts
  g   leakage group of the instruction: "mnemonic@class" when it occurs often enough in the
      training window, otherwise its instruction class ("cls:<class>")
  k   one pulse shape per (group, feature), expanded in a triangle basis

Because p_e does not depend on the trace, the normal equations of the ridge fit are built
from sufficient statistics instead of per-trace design matrices:

    X^T X = sum_{e,e' close} sum_{f,f'} (sum_i d_ief d_ie'f') * Be^T Be'
    X^T y = sum_e sum_f Be^T (sum_i d_ief y_i)

where Be is the (masked) basis placed at p_e. This makes per-mnemonic kernels over
thousands of traces affordable.
"""
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import oaconvolve

from framework.waveform.trace_synthesizer import instruction_class

FEATURES = ["reg_hd", "dst_hw", "mem_data_hw", "mem_data_hd", "mem_addr_hd"]


def hw32(v: int) -> int:
    return bin(v & 0xFFFFFFFF).count("1")


def switching_features(log: List[Dict]) -> np.ndarray:
    """(E, 5) switching features per executed instruction."""
    out = np.zeros((len(log), len(FEATURES)), np.float32)
    for i, e in enumerate(log):
        out[i, 0] = e["simulated_reg_hd"]
        out[i, 1] = sum(hw32(t["new"]) for t in e["reg_transitions"].values())
        out[i, 2] = e["simulated_mem_data_hw"]
        out[i, 3] = e["simulated_mem_data_hd"]
        out[i, 4] = e["simulated_mem_addr_hd"]
    return out


def leakage_group(e: Dict) -> str:
    return f"{e['mnemonic'].split('.')[0]}@{instruction_class(e)}"


class DataLeakageModel:
    def __init__(self, ref_log: List[Dict], positions: np.ndarray, lags=(-10, 130), step: int = 4,
                 min_group: int = 8):
        self.ref_log = ref_log
        self.pos = np.asarray(positions, float)
        self.L0, self.L1 = lags
        self.step = step
        self.centers = np.arange(self.L0, self.L1 + 1, step)
        self.nb = len(self.centers)
        self.min_group = min_group
        self.raw_groups = np.array([leakage_group(e) for e in ref_log])
        self.classes = np.array(["cls:" + instruction_class(e) for e in ref_log])
        self.groups = None; self.blocks = None; self.w = None; self.mean = None

    # ------------------------------------------------------------------ helpers
    def _assign_groups(self, sel: np.ndarray, varying: np.ndarray):
        u, c = np.unique(self.raw_groups[sel], return_counts=True)
        keep = set(u[c >= self.min_group])
        g = np.where(np.isin(self.raw_groups, list(keep)), self.raw_groups, self.classes)
        self.groups = g
        # one block per (group, feature) where the feature varies for some selected event
        blocks = {}
        for e in np.flatnonzero(sel):
            for f in range(len(FEATURES)):
                if varying[e, f] and (g[e], f) not in blocks:
                    blocks[(g[e], f)] = len(blocks) * self.nb
        self.blocks = blocks

    def _basis_at(self, p: float, lo: int, hi: int, mask: np.ndarray):
        """Rows t in [lo,hi) where t - p in [L0-step, L1+step]; returns (t0, (L, nb) matrix)."""
        t0 = max(lo, int(np.floor(p + self.L0 - self.step)))
        t1 = min(hi, int(np.ceil(p + self.L1 + self.step)) + 1)
        if t1 <= t0:
            return t0, np.zeros((0, self.nb))
        u = np.arange(t0, t1) - p
        Bm = np.maximum(0, 1 - np.abs(u[:, None] - self.centers[None, :]) / self.step)
        return t0, Bm * mask[t0 - lo:t1 - lo, None]

    # ------------------------------------------------------------------ statistics
    def statistics(self, D: np.ndarray, Y: np.ndarray, lo: int, hi: int, mask: np.ndarray):
        """D: (N, E, F) deviations; Y: (N, hi-lo) residual traces. Returns (XtX, Xty, yty)."""
        sel = self._sel
        es = np.flatnonzero(sel)
        F = len(FEATURES)
        Ds = D[:, es, :].reshape(len(D), -1).astype(np.float64)        # (N, Es*F)
        C = Ds.T @ Ds                                                   # (Es*F, Es*F)
        M = (Ds.T.astype(np.float32) @ (Y * mask[None, :]).astype(np.float32)).astype(np.float64)  # (Es*F, S)
        K = len(self.blocks) * self.nb
        XtX = np.zeros((K, K)); Xty = np.zeros(K)
        bases = [self._basis_at(self.pos[e], lo, hi, mask) for e in es]
        cols = [[self.blocks.get((self.groups[e], f)) for f in range(F)] for e in es]
        for a, (ta, Ba) in enumerate(bases):
            if len(Ba) == 0:
                continue
            for f in range(F):
                ca = cols[a][f]
                if ca is not None:
                    Xty[ca:ca + self.nb] += Ba.T @ M[a * F + f, ta - lo: ta - lo + len(Ba)]
            for b in range(a, len(es)):
                tb, Bb = bases[b]
                if tb >= ta + len(Ba):
                    break                                               # events are time-ordered
                s0, s1 = max(ta, tb), min(ta + len(Ba), tb + len(Bb))
                if s1 <= s0:
                    continue
                O = Ba[s0 - ta:s1 - ta].T @ Bb[s0 - tb:s1 - tb]
                for f in range(F):
                    ca = cols[a][f]
                    if ca is None:
                        continue
                    for f2 in range(F):
                        cb = cols[b][f2]
                        if cb is None:
                            continue
                        v = C[a * F + f, b * F + f2]
                        if v == 0:
                            continue
                        XtX[ca:ca + self.nb, cb:cb + self.nb] += v * O
                        if b != a:
                            XtX[cb:cb + self.nb, ca:ca + self.nb] += v * O.T
        yty = float(np.sum((Y * mask[None, :]) ** 2))
        return XtX, Xty, yty

    def prepare(self, D_train: np.ndarray, lo: int, hi: int):
        self._sel = (self.pos >= lo - self.L1 - self.step - 1) & (self.pos < hi - self.L0 + self.step + 1)
        varying = D_train.std(axis=0) > 1e-9
        self._assign_groups(self._sel, varying)
        return self

    @staticmethod
    def solve(XtX, Xty, alpha):
        used = np.diag(XtX) > 0
        w = np.zeros(len(Xty))
        A = XtX[np.ix_(used, used)]
        lam = alpha * np.trace(A) / len(A)
        w[used] = np.linalg.solve(A + lam * np.eye(len(A)), Xty[used])
        return w

    # ------------------------------------------------------------------ prediction
    def predict(self, d: np.ndarray, n: int, lo: int = 0, hi: Optional[int] = None) -> np.ndarray:
        """d: (E, F) deviations of one trace -> data part on samples [lo, hi)."""
        hi = n if hi is None else hi
        M = self.L1 + self.step + 2
        origin = lo - M
        m = (hi - lo) + M + (-self.L0) + self.step + 2
        ok = (self.pos >= lo - self.L1 - self.step - 1) & (self.pos < hi - self.L0 + self.step + 1)
        out = np.zeros(hi - lo)
        lags = np.arange(self.L0 - self.step, self.L1 + self.step + 1)
        Bfull = np.maximum(0, 1 - np.abs(lags[:, None] - self.centers[None, :]) / self.step)
        for (g, f), c in self.blocks.items():
            idx = ok & (self.groups == g)
            if not idx.any():
                continue
            vals = d[idx, f]
            if not np.any(vals):
                continue
            tr = np.zeros(m)
            p = self.pos[idx] - origin
            fl = np.floor(p).astype(int); fr = p - fl
            for q, v in ((fl, vals * (1 - fr)), (fl + 1, vals * fr)):
                good = (q >= 0) & (q < m)
                np.add.at(tr, q[good], v[good])
            k = Bfull @ self.w[c:c + self.nb]
            full = oaconvolve(tr, k)
            out += full[M - lags[0]: M - lags[0] + hi - lo]
        return out

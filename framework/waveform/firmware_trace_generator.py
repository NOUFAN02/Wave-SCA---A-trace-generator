"""
Full synthetic trace generation for any firmware, using a DeviceProfile.

Sample axis: sample 0 = `pre_trigger` samples before the first instruction of the called
function; an instruction starting at cycle c sits at  pre_trigger + c * samples_per_cycle
(fractional positions are split over the two neighbouring samples).

The shared waveform uses each instruction's AVERAGE features over a reference set of runs
with random inputs; the data term uses each trace's deviation from that average:
  - constant-timing code (same instruction sequence for every input): per-instruction averages
  - data-dependent timing: averages per instruction ADDRESS (same instruction, any iteration)
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import oaconvolve

from framework.waveform.device_profile import DeviceProfile
from framework.waveform.trace_synthesizer import (
    BASE_IDX, DATA_FEATURES, FEATURES, INSTRUCTION_CLASSES, event_features, instruction_class,
    split_data_features,
)

# Pulses borrowed by instruction classes that never occurred in the profile's training data
# (multi-register transfers move data to/from memory -> average of the load and store pulses).
FALLBACKS = {"multi_transfer": ("load_ram", "store")}
DEFAULT_FALLBACK = ("alu",)


class FirmwareTraceGenerator:
    def __init__(self, profile: DeviceProfile, min_class_events: int = 1):
        self.p = profile
        self.lag_min = int(profile.lags[0])
        self.unseen = profile.unseen_classes(min_class_events)
        self.kernels = profile.feature_kernels.copy()
        self.data_kernels = profile.data_kernels.copy()
        for c in self.unseen:
            donors = [d for d in FALLBACKS.get(c, DEFAULT_FALLBACK) if d not in self.unseen] or ["alu"]
            self.kernels[FEATURES.index(c)] = np.mean(
                [profile.feature_kernels[FEATURES.index(d)] for d in donors], axis=0)
            for i, name in enumerate(DATA_FEATURES):
                feat, cls = name.split("@")
                if cls == c:
                    donor_rows = [DATA_FEATURES.index(f"{feat}@{d}") for d in donors
                                  if f"{feat}@{d}" in DATA_FEATURES]
                    if donor_rows:
                        self.data_kernels[i] = np.mean(profile.data_kernels[donor_rows], axis=0)

    # ------------------------------------------------------------------ helpers
    def _stamp(self, n: int, pos: np.ndarray, vals: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """sum_e vals[e] * kernel(t - pos[e]) for t in [0, n), pos fractional."""
        x = np.zeros(n + len(kernel) + 1)
        fl = np.floor(pos).astype(np.int64)
        fr = pos - fl
        for p, v in ((fl, vals * (1 - fr)), (fl + 1, vals * fr)):
            ok = (p >= 0) & (p < n) & (v != 0)
            np.add.at(x, p[ok], v[ok])
        full = oaconvolve(x, kernel)
        return full[-self.lag_min:-self.lag_min + n]

    def positions(self, log: List[Dict[str, Any]], pre_trigger: float) -> Tuple[np.ndarray, np.ndarray]:
        spc = self.p.samples_per_cycle
        pos = np.array([pre_trigger + e["start_cycle"] * spc for e in log], dtype=float)
        end = log[-1]["cumulative_cycle"] if log else 0
        clk = pre_trigger + np.arange(end) * spc
        return pos, clk

    @staticmethod
    def _signature(log):
        return tuple((e["address"], e["start_cycle"]) for e in log)

    def reference_means(self, ref_logs: List[List[Dict[str, Any]]]):
        """Average features from reference runs (per event if timing is constant, else per address)."""
        if len({self._signature(l) for l in ref_logs}) == 1:
            return "event", np.mean([event_features(l) for l in ref_logs], axis=0)
        sums: Dict[int, np.ndarray] = {}
        counts: Dict[int, int] = {}
        for l in ref_logs:
            for e, f in zip(l, event_features(l)):
                sums[e["address"]] = sums.get(e["address"], 0) + f
                counts[e["address"]] = counts.get(e["address"], 0) + 1
        return "address", {a: sums[a] / counts[a] for a in sums}

    def noise(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Measurement noise: coloured like the measured noise if the profile has a noise kernel."""
        k = self.p.noise_kernel
        if k is None:
            return rng.normal(0.0, self.p.noise_std, n)
        white = rng.normal(0.0, 1.0, n + len(k) - 1)
        return oaconvolve(white, k, mode="valid")[:n] * self.p.noise_std

    # ------------------------------------------------------------------ generation
    def synthesize(self, logs: List[List[Dict[str, Any]]], ref_logs: List[List[Dict[str, Any]]],
                   pre_trigger: float = 50, post_trigger: int = 200, noise: bool = True,
                   rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Return (traces (N, n_samples) float32, info)."""
        rng = rng or np.random.default_rng()
        mode, means = self.reference_means(ref_logs)
        longest = max(l[-1]["cumulative_cycle"] for l in logs)
        n = int(np.ceil(pre_trigger + longest * self.p.samples_per_cycle)) + post_trigger
        out = np.empty((len(logs), n), dtype=np.float32)
        shared_cache: Dict[Any, np.ndarray] = {}

        for i, log in enumerate(logs):
            pos, clk = self.positions(log, pre_trigger)
            F = event_features(log)
            if mode == "event" and len(log) == len(means):
                Fbar = means
            elif mode == "address":
                Fbar = np.stack([means.get(e["address"], f) for e, f in zip(log, F)])
            else:
                Fbar = F  # sequence not covered by the reference runs: no data deviation
            key = self._signature(log) if mode == "event" else None
            shared = shared_cache.get(key) if key is not None else None
            if shared is None:
                shared = np.full(n, self.p.intercept)
                shared += self._stamp(n, clk, np.ones(len(clk)), self.p.clock_kernel)
                for k in range(len(FEATURES)):
                    shared += self._stamp(n, pos, Fbar[:, k], self.kernels[k])
                if key is not None:
                    shared_cache[key] = shared
            trace = shared.copy()
            classes = [instruction_class(e) for e in log]
            dev = split_data_features(classes, F[:, BASE_IDX] - Fbar[:, BASE_IDX])
            for d in np.flatnonzero(np.any(dev != 0, axis=0)):
                trace += self._stamp(n, pos, dev[:, d], self.data_kernels[d])
            if noise:
                trace += self.noise(n, rng)
            out[i] = trace

        classes = [instruction_class(e) for e in logs[0]]
        info = {
            "n_samples": n,
            "pre_trigger": pre_trigger,
            "samples_per_cycle": self.p.samples_per_cycle,
            "timing_mode": "constant" if mode == "event" else "data-dependent",
            "instructions_first_trace": len(logs[0]),
            "cycles_first_trace": int(logs[0][-1]["cumulative_cycle"]),
            "class_counts_first_trace": {c: classes.count(c) for c in INSTRUCTION_CLASSES},
            "fallback_classes": [c for c in self.unseen if c in classes],
            "fallback_fraction": float(np.mean([c in self.unseen for c in classes])) if classes else 0.0,
        }
        return out, info

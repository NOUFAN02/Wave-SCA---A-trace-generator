"""
Device profile: the learned trace equation for ONE hardware / measurement setup
(chip, board, probe, clock, scope), independent of the firmware.

    v(t) = c + sum_cycles h_clk(t - s_c)
             + sum_events sum_k  fbar_k(e)               h_k(t - s_e)     (shared waveform)
             + sum_events sum_d (f_d(e) - fbar_d(e))      g_d(t - s_e)     (data leakage)
             + noise

Kernels are stored in raw feature units (volts per unit feature), so a generator only
needs the emulator's features. Built by scripts/build_device_profile.py from measured traces.
"""
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from framework.waveform.trace_synthesizer import (
    DATA_FEATURES, FEATURES, INSTRUCTION_CLASSES, InstructionTraceSynthesizer,
)


@dataclass
class DeviceProfile:
    lags: np.ndarray                 # (L,) sample offsets of every kernel tap relative to the event
    intercept: float                 # c
    clock_kernel: np.ndarray         # (L,) h_clk
    feature_kernels: np.ndarray      # (len(FEATURES), L) h_k
    data_kernels: np.ndarray         # (len(DATA_FEATURES), L) g_d
    samples_per_cycle: float
    noise_std: float                 # volts, typical per-sample residual noise
    class_event_counts: Dict[str, int]  # training events per instruction class (coverage)
    feature_names: List[str] = field(default_factory=lambda: list(FEATURES))
    data_feature_names: List[str] = field(default_factory=lambda: list(DATA_FEATURES))
    metadata: Dict[str, Any] = field(default_factory=dict)
    # FIR filter that colours white noise like the measured noise (unit-variance output scaled
    # by noise_std); None -> white Gaussian noise.
    noise_kernel: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ build
    @staticmethod
    def noise_kernel_from_residuals(residuals: np.ndarray, n_fft: int = 512, taps: int = 129) -> np.ndarray:
        """
        FIR kernel whose output, for unit white noise input, has the average power spectrum
        of the measured residual noise (rows = traces) and unit variance.
        """
        segs = [r[s:s + n_fft] for r in residuals for s in range(0, len(r) - n_fft + 1, n_fft // 2)]
        win = np.hanning(n_fft)
        psd = np.mean([np.abs(np.fft.rfft((x - x.mean()) * win)) ** 2 for x in segs], axis=0)
        kernel = np.fft.fftshift(np.fft.irfft(np.sqrt(psd), n_fft))      # zero-phase impulse response
        mid = n_fft // 2
        kernel = kernel[mid - taps // 2: mid + taps // 2 + 1] * np.hanning(taps + 2)[1:-1]
        return kernel / np.sqrt(np.sum(kernel ** 2))


    @classmethod
    def from_synthesizer(cls, synth: InstructionTraceSynthesizer, samples_per_cycle: float,
                         noise_std: float, class_event_counts: Dict[str, int],
                         metadata: Dict[str, Any]) -> "DeviceProfile":
        L = len(synth.lags)
        w = synth.w_mean
        intercept, clock = float(w[0]), w[1:1 + L]
        feat = w[1 + L:].reshape(len(FEATURES), L) / synth.mean_scale[:, None]
        data = synth.w_data.reshape(len(DATA_FEATURES), L) / synth.data_scale[:, None]
        return cls(np.asarray(synth.lags), intercept, np.asarray(clock), feat, data,
                   float(samples_per_cycle), float(noise_std), dict(class_event_counts),
                   metadata=dict(metadata))

    # ------------------------------------------------------------------ persistence
    def save(self, path: str) -> None:
        meta = {"intercept": self.intercept, "samples_per_cycle": self.samples_per_cycle,
                "noise_std": self.noise_std, "class_event_counts": self.class_event_counts,
                "feature_names": self.feature_names, "data_feature_names": self.data_feature_names,
                "metadata": self.metadata}
        arrays = dict(lags=self.lags, clock_kernel=self.clock_kernel,
                      feature_kernels=self.feature_kernels, data_kernels=self.data_kernels,
                      meta=np.array(json.dumps(meta)))
        if self.noise_kernel is not None:
            arrays["noise_kernel"] = self.noise_kernel
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str) -> "DeviceProfile":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta["feature_names"] != list(FEATURES) or meta["data_feature_names"] != list(DATA_FEATURES):
            raise ValueError(f"{path}: profile features do not match this framework version")
        return cls(z["lags"], meta["intercept"], z["clock_kernel"], z["feature_kernels"], z["data_kernels"],
                   meta["samples_per_cycle"], meta["noise_std"], meta["class_event_counts"],
                   meta["feature_names"], meta["data_feature_names"], meta["metadata"],
                   z["noise_kernel"] if "noise_kernel" in z.files else None)

    def unseen_classes(self, min_events: int = 1) -> List[str]:
        """Instruction classes with too few training events for a reliable pulse shape."""
        return [c for c in INSTRUCTION_CLASSES if self.class_event_counts.get(c, 0) < min_events]

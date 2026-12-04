import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple
from framework.models.aes import SBOX
from framework.paths import TRACES_PATH, resolve_data_path

class SNRProfiler:
    """
    Physical Signal-to-Noise Ratio (SNR) Profiler.
    Computes Mangard's univariate SNR across time samples:
      SNR(t) = Var_x(E[T(t) | x]) / E_x[Var(T(t) | x)]
    Identifies data-dependent physical leakage samples independent of linear models.
    """
    def __init__(self, traces_path: str = TRACES_PATH):
        self.traces_path = traces_path
        self._traces = None

    @property
    def traces(self):
        if self._traces is None:
            self.traces_path = resolve_data_path(self.traces_path)
            self._traces = np.load(self.traces_path, mmap_mode="r")
        return self._traces

    def compute_snr(
        self,
        plaintexts: np.ndarray,
        byte_idx: int = 0,
        key_byte: int = 0xCA,
        sample_range: Tuple[int, int] = (2000, 3500),
        num_traces: int = 5000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute univariate SNR profile across specified sample range."""
        N = min(num_traces, len(plaintexts))
        start_samp, end_samp = sample_range
        M = end_samp - start_samp

        # Target intermediate state x = SBox(P[b] ^ K[b])
        intermediates = SBOX[plaintexts[:N, byte_idx] ^ key_byte]

        # Load trace window
        T = np.array(self.traces[:N, start_samp:end_samp], dtype=np.float64)

        # Compute conditional means and variances for each intermediate class x in 0..255
        means_per_class = []
        vars_per_class = []
        counts_per_class = []

        for x in range(256):
            mask = (intermediates == x)
            count = int(np.count_nonzero(mask))
            if count > 1:
                class_traces = T[mask]
                means_per_class.append(np.mean(class_traces, axis=0))
                vars_per_class.append(np.var(class_traces, axis=0))
                counts_per_class.append(count)

        means_arr = np.array(means_per_class) # (num_classes, M)
        vars_arr = np.array(vars_per_class)   # (num_classes, M)
        weights = np.array(counts_per_class, dtype=np.float64) / float(N)

        # Weighted variance of the conditional means: Var_x(E[T | x])
        overall_mean = np.sum(means_arr * weights[:, None], axis=0)
        signal_var = np.sum(weights[:, None] * ((means_arr - overall_mean[None, :]) ** 2), axis=0)

        # Weighted mean of the conditional variances: E_x[Var(T | x)]
        noise_var = np.sum(weights[:, None] * vars_arr, axis=0)

        snr_profile = signal_var / (noise_var + 1e-12)
        sample_indices = np.arange(start_samp, end_samp)
        return sample_indices, snr_profile

    def plot_snr_profile(
        self,
        sample_indices: np.ndarray,
        snr_profile: np.ndarray,
        output_path: str = "results/physical_snr_profile.png"
    ):
        """Generate publication plot of the physical SNR profile."""
        plt.figure(figsize=(12, 4.5))
        plt.plot(sample_indices, snr_profile, color="#1f77b4", linewidth=1.2, label="Univariate Physical SNR")
        peak_idx = np.argmax(snr_profile)
        peak_samp = sample_indices[peak_idx]
        peak_val = snr_profile[peak_idx]

        plt.scatter([peak_samp], [peak_val], color="red", zorder=5, label=f"Max SNR={peak_val:.4f} at Sample {peak_samp}")
        plt.axvline(2285, color="green", linestyle="--", alpha=0.7, label="CPA Peak Sample 2285")
        plt.title("Physical Signal-to-Noise Ratio (SNR) Profile (AES-128 S-box Intermediate)")
        plt.xlabel("Sample Index")
        plt.ylabel("Physical SNR")
        plt.legend(loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()


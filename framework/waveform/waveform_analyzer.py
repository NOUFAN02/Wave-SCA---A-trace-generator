import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
from framework.paths import TRACES_PATH, resolve_data_path

class WaveformAnalyzer:
    """Module for waveform inspection, statistical profiling, and leakage localization."""
    def __init__(self, traces_path: str = TRACES_PATH):
        self.traces_path = traces_path
        self._traces = None

    @property
    def traces(self):
        if self._traces is None:
            self.traces_path = resolve_data_path(self.traces_path)
            self._traces = np.load(self.traces_path, mmap_mode="r")
        return self._traces

    def compute_mean_and_std(self, num_traces: int = 2000, chunk_size: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """Compute sample-wise mean and standard deviation across traces using chunked processing."""
        total_traces, num_samples = self.traces.shape
        N = min(num_traces, total_traces)
        
        sum_t = np.zeros(num_samples, dtype=np.float64)
        sum_t2 = np.zeros(num_samples, dtype=np.float64)
        
        for i in range(0, N, chunk_size):
            chunk_end = min(i + chunk_size, N)
            chunk = np.array(self.traces[i:chunk_end], dtype=np.float64)
            sum_t += np.sum(chunk, axis=0)
            sum_t2 += np.sum(chunk ** 2, axis=0)
            
        mean = sum_t / N
        variance = (sum_t2 / N) - (mean ** 2)
        variance = np.maximum(variance, 0.0)
        std = np.sqrt(variance)
        return mean, std

    def analyze_spectral_characteristics(self, sample_window: Tuple[int, int] = (2000, 3000)) -> Dict[str, Any]:
        """Estimate clock period and sampling harmonics using autocorrelation and FFT."""
        start, end = sample_window
        mean_slice, _ = self.compute_mean_and_std(num_traces=1000)
        sig = mean_slice[start:end] - np.mean(mean_slice[start:end])
        
        # Autocorrelation
        corr = np.correlate(sig, sig, mode="full")
        corr = corr[len(sig)-1:]
        
        # Local peaks in autocorrelation
        peak_lags = []
        for i in range(5, min(300, len(corr)-1)):
            if corr[i] > corr[i-1] and corr[i] > corr[i+1]:
                peak_lags.append(i)
                
        # Estimate fundamental clock period
        lag_diffs = np.diff(peak_lags[:6]) if len(peak_lags) >= 6 else []
        est_period = float(np.median(lag_diffs)) if len(lag_diffs) > 0 else 31.0
        
        return {
            "sample_window": sample_window,
            "peak_lags": peak_lags[:10],
            "estimated_clock_period_samples": est_period
        }

    def evaluate_group_stability(
        self,
        correlations_by_group: List[np.ndarray],
        sample_indices: List[int]
    ) -> Dict[str, Any]:
        """Assess whether correlation peaks at specific samples remain stable across trace groups."""
        stability = {}
        for s in sample_indices:
            values = [float(cg[s]) for cg in correlations_by_group]
            stability[str(s)] = {
                "sample": s,
                "values": values,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "cv": float(np.std(values) / (abs(np.mean(values)) + 1e-12))
            }
        return stability


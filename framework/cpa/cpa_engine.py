import numpy as np
from typing import Tuple, Dict, Any, Optional
from framework.models.leakage_models import LeakageModel
from framework.paths import TRACES_PATH, resolve_data_path

class CPAEngine:
    """
    High-performance, memory-efficient Correlation Power Analysis (CPA) Engine.
    Computes Pearson correlation between hypothetical leakage matrices and measured traces.
    """
    def __init__(self, traces_path: str = TRACES_PATH):
        self.traces_path = traces_path
        self._traces_mmap = None

    @property
    def traces(self):
        if self._traces_mmap is None:
            self.traces_path = resolve_data_path(self.traces_path)
            self._traces_mmap = np.load(self.traces_path, mmap_mode="r")
        return self._traces_mmap

    def run_cpa(
        self,
        plaintexts: np.ndarray,
        byte_idx: int,
        leakage_model: LeakageModel,
        trace_indices: Optional[np.ndarray] = None,
        sample_range: Tuple[int, int] = (0, 15000),
        sample_step: int = 1,
        sample_chunk_size: int = 500
    ) -> Dict[str, Any]:
        """
        Execute CPA for a specific AES byte hypothesis across specified traces and sample window.
        Processes samples in manageable chunks to preserve memory.
        """
        total_traces, total_samples = self.traces.shape
        if trace_indices is None:
            trace_indices = np.arange(total_traces)
        
        N = len(trace_indices)
        start_samp, end_samp = sample_range
        start_samp = max(0, start_samp)
        end_samp = min(total_samples, end_samp)
        
        # Subsampled sample indices
        selected_samples = np.arange(start_samp, end_samp, sample_step)
        M = len(selected_samples)
        
        # 1. Generate hypothetical leakage matrix H (N x 256)
        H_raw = leakage_model.generate_hypotheses(plaintexts[trace_indices], byte_idx).astype(np.float32)
        H_mean = np.mean(H_raw, axis=0, keepdims=True)
        H_centered = H_raw - H_mean
        H_norm = np.sqrt(np.sum(H_centered ** 2, axis=0))  # (256,)
        
        # Output correlation matrix: 256 key hypotheses x M samples
        corr_matrix = np.zeros((256, M), dtype=np.float32)
        
        # 2. Process sample chunks across all selected traces
        for chunk_start in range(0, M, sample_chunk_size):
            chunk_end = min(chunk_start + sample_chunk_size, M)
            chunk_sample_indices = selected_samples[chunk_start:chunk_end]
            
            # Read chunk from memory-mapped traces
            # When step == 1 and chunk is contiguous, slice directly
            is_contiguous = (sample_step == 1)
            if is_contiguous:
                actual_start = chunk_sample_indices[0]
                actual_end = chunk_sample_indices[-1] + 1
                T_chunk = np.array(self.traces[trace_indices, actual_start:actual_end], dtype=np.float32)
            else:
                T_chunk = np.array(self.traces[trace_indices[:, None], chunk_sample_indices], dtype=np.float32)
                
            T_mean = np.mean(T_chunk, axis=0, keepdims=True)
            T_centered = T_chunk - T_mean
            T_norm = np.sqrt(np.sum(T_centered ** 2, axis=0))  # (chunk_len,)
            
            # Vectorized numerator: (256, N) @ (N, chunk_len) -> (256, chunk_len)
            numerator = H_centered.T @ T_centered
            denominator = H_norm[:, None] * T_norm[None, :] + 1e-12
            
            corr_matrix[:, chunk_start:chunk_end] = numerator / denominator
            
        # 3. Analyze rankings
        abs_corrs = np.abs(corr_matrix)
        max_abs_per_key = np.max(abs_corrs, axis=1)        # (256,)
        best_sample_per_key = selected_samples[np.argmax(abs_corrs, axis=1)]
        signed_at_best_sample = np.array([
            corr_matrix[k, np.argmax(abs_corrs[k])] for k in range(256)
        ])
        
        ranking = np.argsort(max_abs_per_key)[::-1]
        
        best_guess = int(ranking[0])
        best_corr = float(signed_at_best_sample[best_guess])
        best_sample = int(best_sample_per_key[best_guess])
        runner_up = int(ranking[1])
        runner_up_corr = float(signed_at_best_sample[runner_up])
        margin = float(max_abs_per_key[best_guess] - max_abs_per_key[runner_up])
        
        return {
            "byte_idx": byte_idx,
            "leakage_model": leakage_model.name,
            "num_traces": N,
            "sample_range": (int(start_samp), int(end_samp)),
            "sample_step": int(sample_step),
            "selected_samples": selected_samples,
            "correlation_matrix": corr_matrix,
            "ranking": ranking.tolist(),
            "max_abs_per_key": max_abs_per_key,
            "signed_at_best_sample": signed_at_best_sample,
            "best_sample_per_key": best_sample_per_key,
            "best_guess": best_guess,
            "best_corr": best_corr,
            "best_sample": best_sample,
            "runner_up": runner_up,
            "runner_up_corr": runner_up_corr,
            "margin": margin
        }


import numpy as np
from scipy import stats
from typing import Dict, Any, List, Tuple
from framework.models.leakage_models import LeakageModel
from framework.cpa.cpa_engine import CPAEngine

class StatisticalControls:
    """
    Validation, null-distribution evaluation, permutation testing,
    and multiple-testing / selection bias correction.
    """
    def __init__(self, cpa_engine: CPAEngine):
        self.cpa = cpa_engine

    def fixed_sample_cpa(
        self,
        plaintexts: np.ndarray,
        byte_idx: int,
        leakage_model: LeakageModel,
        sample_idx: int,
        trace_indices: np.ndarray
    ) -> Dict[str, Any]:
        """Compute CPA scores for all 256 hypotheses at a single fixed sample."""
        res = self.cpa.run_cpa(
            plaintexts=plaintexts,
            byte_idx=byte_idx,
            leakage_model=leakage_model,
            trace_indices=trace_indices,
            sample_range=(sample_idx, sample_idx + 1),
            sample_step=1
        )
        scores = res["correlation_matrix"][:, 0]
        ranking = np.argsort(np.abs(scores))[::-1]
        
        return {
            "sample_idx": sample_idx,
            "scores": scores,
            "ranking": ranking.tolist(),
            "best_guess": int(ranking[0]),
            "best_corr": float(scores[ranking[0]]),
            "runner_up": int(ranking[1]),
            "runner_up_corr": float(scores[ranking[1]]),
            "margin": float(abs(scores[ranking[0]]) - abs(scores[ranking[1]]))
        }

    def independent_validation(
        self,
        plaintexts: np.ndarray,
        byte_idx: int,
        leakage_model: LeakageModel,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        sample_range: Tuple[int, int] = (2000, 2500)
    ) -> Dict[str, Any]:
        """Perform training CPA on train_indices and evaluate generalization on val_indices."""
        train_res = self.cpa.run_cpa(
            plaintexts=plaintexts,
            byte_idx=byte_idx,
            leakage_model=leakage_model,
            trace_indices=train_indices,
            sample_range=sample_range
        )
        candidate = train_res["best_guess"]
        best_sample = train_res["best_sample"]
        
        val_res = self.cpa.run_cpa(
            plaintexts=plaintexts,
            byte_idx=byte_idx,
            leakage_model=leakage_model,
            trace_indices=val_indices,
            sample_range=sample_range
        )
        
        val_candidate = val_res["best_guess"]
        val_candidate_rank = val_res["ranking"].index(candidate) + 1
        val_candidate_corr = float(val_res["signed_at_best_sample"][candidate])
        val_at_train_sample = float(val_res["correlation_matrix"][candidate, best_sample - sample_range[0]])
        
        return {
            "train_num_traces": len(train_indices),
            "val_num_traces": len(val_indices),
            "train_candidate": candidate,
            "train_sample": best_sample,
            "train_corr": train_res["best_corr"],
            "val_candidate": val_candidate,
            "val_candidate_rank": val_candidate_rank,
            "val_candidate_corr": val_candidate_corr,
            "val_at_train_sample": val_at_train_sample,
            "confirmed": (candidate == val_candidate and val_candidate_rank == 1)
        }

    def group_consistency_analysis(
        self,
        plaintexts: np.ndarray,
        byte_idx: int,
        leakage_model: LeakageModel,
        sample_idx: int,
        num_groups: int = 5,
        group_size: int = 2000
    ) -> List[Dict[str, Any]]:
        """Evaluate key ranking and correlation across independent non-overlapping trace groups."""
        results = []
        for g in range(num_groups):
            start = g * group_size
            end = start + group_size
            indices = np.arange(start, end)
            
            fixed_res = self.fixed_sample_cpa(
                plaintexts=plaintexts,
                byte_idx=byte_idx,
                leakage_model=leakage_model,
                sample_idx=sample_idx,
                trace_indices=indices
            )
            results.append({
                "group": g + 1,
                "start_idx": start,
                "end_idx": end,
                "best_guess": fixed_res["best_guess"],
                "best_corr": fixed_res["best_corr"],
                "runner_up": fixed_res["runner_up"],
                "runner_up_corr": fixed_res["runner_up_corr"],
                "margin": fixed_res["margin"]
            })
        return results

    def permutation_null_control(
        self,
        plaintexts: np.ndarray,
        byte_idx: int,
        leakage_model: LeakageModel,
        sample_idx: int,
        num_permutations: int = 100,
        num_traces: int = 2000,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """
        Estimate the empirical null distribution by shuffling plaintext labels.
        Evaluates the maximum spurious correlation across all 256 hypotheses.
        """
        rng = np.random.default_rng(random_seed)
        indices = np.arange(num_traces)
        
        # Read traces at fixed sample
        T = np.array(self.cpa.traces[indices, sample_idx], dtype=np.float32)
        T_centered = T - np.mean(T)
        T_norm = np.linalg.norm(T_centered)
        
        max_corrs_per_perm = []
        
        # Pre-generate un-shuffled hypotheses matrix
        H_base = leakage_model.generate_hypotheses(plaintexts[indices], byte_idx).astype(np.float32)
        
        for _ in range(num_permutations):
            perm_indices = rng.permutation(num_traces)
            H_perm = H_base[perm_indices]
            H_centered = H_perm - np.mean(H_perm, axis=0, keepdims=True)
            H_norm = np.sqrt(np.sum(H_centered ** 2, axis=0))
            
            corrs = (H_centered.T @ T_centered) / (H_norm * T_norm + 1e-12)
            max_corrs_per_perm.append(float(np.max(np.abs(corrs))))
            
        max_corrs = np.array(max_corrs_per_perm)
        return {
            "num_permutations": num_permutations,
            "num_traces": num_traces,
            "sample_idx": sample_idx,
            "null_max_mean": float(np.mean(max_corrs)),
            "null_max_std": float(np.std(max_corrs)),
            "null_max_95th": float(np.percentile(max_corrs, 95)),
            "null_max_99th": float(np.percentile(max_corrs, 99)),
            "null_max_extreme": float(np.max(max_corrs))
        }

    def selection_bias_analysis(
        self,
        num_traces: int,
        num_hypotheses: int = 256,
        num_samples: int = 15000,
        alpha: float = 0.05
    ) -> Dict[str, Any]:
        """
        Compute theoretical statistical thresholds accounting for multi-hypothesis and multi-sample testing.
        Applies Bonferroni correction and extreme value analysis.
        """
        # Standard uncorrected threshold
        z_single = stats.norm.ppf(1 - alpha / 2)
        r_single = z_single / np.sqrt(num_traces)
        
        # Multiple hypotheses only (K = 256)
        alpha_k = alpha / num_hypotheses
        z_k = stats.norm.ppf(1 - alpha_k / 2)
        r_k = z_k / np.sqrt(num_traces)
        
        # Full selection bias: K hypotheses x M independent time samples
        # Note: Samples in an oscilloscope trace are autocorrelated; effective independent samples M_eff <= M.
        # Conservatively assuming M_eff = num_samples:
        total_tests = num_hypotheses * num_samples
        alpha_full = alpha / total_tests
        z_full = stats.norm.ppf(1 - alpha_full / 2)
        r_full = z_full / np.sqrt(num_traces)
        
        return {
            "num_traces": num_traces,
            "num_hypotheses": num_hypotheses,
            "num_samples": num_samples,
            "alpha": alpha,
            "r_single_threshold": float(r_single),
            "r_hypothesis_corrected_threshold": float(r_k),
            "r_full_corrected_threshold": float(r_full)
        }


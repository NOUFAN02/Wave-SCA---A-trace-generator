import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, Any, List
from framework.cpa.cpa_engine import CPAEngine
from framework.models.leakage_models import SBoxOutputHW

class MTDAnalyzer:
    """
    Measurements to Disclosure (MTD) and Key Rank Progression Analyzer.
    Evaluates key rank, candidate correlation, and correlation margin as a function
    of trace count N to determine minimum required traces for disclosure.
    """
    def __init__(self, cpa_engine: CPAEngine):
        self.cpa = cpa_engine

    def evaluate_mtd(
        self,
        plaintexts: np.ndarray,
        byte_idx: int,
        target_key: int,
        trace_counts: List[int],
        sample_range: tuple = (2200, 2400)
    ) -> List[Dict[str, Any]]:
        """Compute key ranking and margin as trace count N increases."""
        hw = SBoxOutputHW()
        results = []

        for N in trace_counts:
            indices = np.arange(min(N, len(plaintexts)))
            res = self.cpa.run_cpa(
                plaintexts=plaintexts,
                byte_idx=byte_idx,
                leakage_model=hw,
                trace_indices=indices,
                sample_range=sample_range,
                sample_step=1
            )
            ranking = res["ranking"]
            target_rank = ranking.index(target_key) + 1
            best_guess = res["best_guess"]
            target_corr = float(res["signed_at_best_sample"][target_key])
            runner_up_corr = float(res["signed_at_best_sample"][res["runner_up"]]) if best_guess == target_key else float(res["signed_at_best_sample"][best_guess])
            margin = float(res["max_abs_per_key"][target_key] - (res["max_abs_per_key"][res["runner_up"]] if best_guess == target_key else res["max_abs_per_key"][best_guess]))

            results.append({
                "trace_count": int(N),
                "target_key_hex": f"0x{target_key:02X}",
                "target_rank": int(target_rank),
                "best_guess_hex": f"0x{best_guess:02X}",
                "target_corr": target_corr,
                "margin": margin,
                "disclosed": bool(target_rank == 1)
            })

        return results

    def plot_mtd_convergence(self, mtd_results: List[Dict[str, Any]], output_path: str = "results/mtd_convergence.png"):
        """Generate publication plot of key rank and correlation vs trace count N."""
        ns = [r["trace_count"] for r in mtd_results]
        ranks = [r["target_rank"] for r in mtd_results]
        corrs = [abs(r["target_corr"]) for r in mtd_results]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

        # Subplot 1: Key Rank (log scale)
        ax1.plot(ns, ranks, marker="o", color="#d62728", linewidth=1.5, label="Target Key Rank")
        ax1.axhline(1, color="green", linestyle="--", alpha=0.7, label="Rank 1 (Disclosed)")
        ax1.set_ylabel("Key Hypothesis Rank")
        ax1.set_yscale("log")
        ax1.set_title("Measurements to Disclosure (MTD): Key Rank Convergence vs Trace Count N")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(loc="upper right")

        # Subplot 2: Correlation Magnitude
        ax2.plot(ns, corrs, marker="s", color="#1f77b4", linewidth=1.5, label="|r| Target Key")
        ax2.set_xlabel("Number of Measured Traces (N)")
        ax2.set_ylabel("Correlation Magnitude |r|")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(loc="lower right")

        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()


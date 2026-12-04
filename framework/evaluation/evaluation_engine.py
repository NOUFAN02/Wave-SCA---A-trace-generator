import numpy as np
from scipy import stats
from typing import Dict, Any, List, Tuple

class EvaluationEngine:
    """
    Model Evaluation and Comparison Engine.
    Computes Pearson correlation, RMSE, MAE, R^2, and statistical significance tests
    for comparative assessment of physical and simulated leakage models.
    """
    def __init__(self):
        pass

    def evaluate_model_fit(
        self,
        predicted: np.ndarray,
        measured: np.ndarray
    ) -> Dict[str, Any]:
        """Compute full statistical goodness-of-fit metrics between predicted and measured arrays."""
        if len(predicted) != len(measured):
            min_len = min(len(predicted), len(measured))
            predicted = predicted[:min_len]
            measured = measured[:min_len]
            
        pred_clean = np.asarray(predicted, dtype=np.float64)
        meas_clean = np.asarray(measured, dtype=np.float64)
        
        # Pearson correlation
        if np.std(pred_clean) > 0 and np.std(meas_clean) > 0:
            pearson_r, p_value = stats.pearsonr(pred_clean, meas_clean)
        else:
            pearson_r, p_value = 0.0, 1.0
            
        # Linear regression alignment for scale/offset invariant error metrics
        slope, intercept, _, _, _ = stats.linregress(pred_clean, meas_clean)
        calibrated_pred = slope * pred_clean + intercept
        
        residuals = meas_clean - calibrated_pred
        mae = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        var_meas = np.var(meas_clean)
        r2 = float(1.0 - (np.var(residuals) / (var_meas + 1e-12))) if var_meas > 0 else 0.0
        
        return {
            "pearson_correlation": float(pearson_r),
            "p_value": float(p_value),
            "mae": mae,
            "rmse": rmse,
            "r_squared": max(0.0, r2),
            "calibration_slope": float(slope),
            "calibration_intercept": float(intercept)
        }

    def compare_models(
        self,
        model_predictions: Dict[str, np.ndarray],
        measured: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Rank multiple leakage models against measured power traces."""
        comparison = []
        for name, pred in model_predictions.items():
            metrics = self.evaluate_model_fit(pred, measured)
            metrics["model_name"] = name
            comparison.append(metrics)
            
        # Rank by absolute Pearson correlation
        comparison.sort(key=lambda x: abs(x["pearson_correlation"]), reverse=True)
        return comparison


import numpy as np
from typing import Dict, Any, List, Optional
from framework.models.instruction_leakage_model import InstructionAwareLeakageModel

class PredictedLeakageGenerator:
    """
    Predicted Leakage Generator.
    Convolves discrete microarchitectural leakage events with the analog
    measurement-channel / probe impulse response.
    """
    def __init__(
        self,
        samples_per_cycle: float = 39.0,
        impulse_decay: float = 25.0,
        impulse_period: float = 39.0,
        scale: float = 1.0
    ):
        self.samples_per_cycle = float(samples_per_cycle)
        self.impulse_decay = float(impulse_decay)
        self.impulse_period = float(impulse_period)
        self.scale = float(scale)
        self._impulse_kernel = self._build_bipolar_impulse_kernel()

    def _build_bipolar_impulse_kernel(self, kernel_len: int = 120) -> np.ndarray:
        """
        Generate empirical bipolar impulse response of AC-coupled measurement probe / PDN:
        Positive spike followed by negative inductive rebound.
        """
        t = np.arange(kernel_len, dtype=np.float64)
        omega = 2.0 * np.pi / self.impulse_period
        decay = np.exp(-t / self.impulse_decay)
        kernel = decay * np.sin(omega * t)
        max_amp = np.max(np.abs(kernel))
        if max_amp > 0:
            kernel /= max_amp
        return kernel.astype(np.float32)

    def generate_discrete_event_leakage(
        self,
        execution_log: List[Dict[str, Any]],
        model: InstructionAwareLeakageModel
    ) -> np.ndarray:
        """Return discrete event-level leakage vector (1 scalar per instruction)."""
        return model.predict_sequence(execution_log)

    def synthesize_continuous_waveform(
        self,
        execution_log: List[Dict[str, Any]],
        model: InstructionAwareLeakageModel,
        start_sample_offset: int = 2285,
        total_samples: int = 15000,
        amplitude_scale: Optional[float] = None
    ) -> np.ndarray:
        """
        Synthesize continuous power waveform by convolving discrete leakage pulses
        with the bipolar RLC impulse response.
        """
        waveform = np.zeros(total_samples, dtype=np.float32)
        event_leakages = self.generate_discrete_event_leakage(execution_log, model)
        
        for evt, leak in zip(execution_log, event_leakages):
            cycle = evt.get("cumulative_cycle", 0)
            sample_idx = int(round(start_sample_offset + cycle * self.samples_per_cycle))
            if 0 <= sample_idx < total_samples:
                waveform[sample_idx] += float(leak)
                
        convolved = np.convolve(waveform, self._impulse_kernel, mode="full")[:total_samples]
        
        s = self.scale if amplitude_scale is None else amplitude_scale
        return (convolved * s).astype(np.float32)

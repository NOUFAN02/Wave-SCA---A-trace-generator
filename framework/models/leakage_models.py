import numpy as np
from framework.models.aes import SBOX, HW_LUT, hamming_weight, hamming_distance, COLUMN_MAJOR_BYTE_ORDER

class LeakageModel:
    """Base class for leakage models generating hypothesis matrix H (N traces x 256 key guesses)."""
    def __init__(self, name: str):
        self.name = name

    def generate_hypotheses(self, plaintexts: np.ndarray, byte_idx: int) -> np.ndarray:
        raise NotImplementedError

class SBoxOutputHW(LeakageModel):
    """Hypothetical leakage proportional to Hamming Weight of S-box output: HW(SBox(P[i] ^ K))."""
    def __init__(self):
        super().__init__("HW(SBox(P ^ K))")

    def generate_hypotheses(self, plaintexts: np.ndarray, byte_idx: int) -> np.ndarray:
        p_byte = plaintexts[:, byte_idx]
        guesses = np.arange(256, dtype=np.uint8)
        # Broadcasting: (N, 1) ^ (1, 256) -> (N, 256)
        xor_matrix = p_byte[:, None] ^ guesses[None, :]
        sbox_out = SBOX[xor_matrix]
        return HW_LUT[sbox_out]

class AddRoundKeyHW(LeakageModel):
    """Hypothetical leakage proportional to Hamming Weight of AddRoundKey output: HW(P[i] ^ K)."""
    def __init__(self):
        super().__init__("HW(P ^ K)")

    def generate_hypotheses(self, plaintexts: np.ndarray, byte_idx: int) -> np.ndarray:
        p_byte = plaintexts[:, byte_idx]
        guesses = np.arange(256, dtype=np.uint8)
        xor_matrix = p_byte[:, None] ^ guesses[None, :]
        return HW_LUT[xor_matrix]

class RegisterOverwriteHD(LeakageModel):
    """
    Hypothetical leakage proportional to Hamming Distance of overwriting plaintext with S-box output:
    HD(P[i], SBox(P[i] ^ K)) = HW(P[i] ^ SBox(P[i] ^ K)).
    """
    def __init__(self):
        super().__init__("HD(P, SBox(P ^ K))")

    def generate_hypotheses(self, plaintexts: np.ndarray, byte_idx: int) -> np.ndarray:
        p_byte = plaintexts[:, byte_idx]
        guesses = np.arange(256, dtype=np.uint8)
        xor_matrix = p_byte[:, None] ^ guesses[None, :]
        sbox_out = SBOX[xor_matrix]
        trans = p_byte[:, None] ^ sbox_out
        return HW_LUT[trans]

class SBoxBitLeakage(LeakageModel):
    """Single bit leakage hypothesis from S-box output: bit b of SBox(P[i] ^ K)."""
    def __init__(self, bit: int):
        super().__init__(f"Bit_{bit}(SBox(P ^ K))")
        self.bit = bit

    def generate_hypotheses(self, plaintexts: np.ndarray, byte_idx: int) -> np.ndarray:
        p_byte = plaintexts[:, byte_idx]
        guesses = np.arange(256, dtype=np.uint8)
        xor_matrix = p_byte[:, None] ^ guesses[None, :]
        sbox_out = SBOX[xor_matrix]
        return ((sbox_out >> self.bit) & 1).astype(np.float32)

class ConsecutiveByteHD(LeakageModel):
    """
    Hamming Distance between S-box outputs of consecutively processed bytes in column-major order:
    HD(SBox(P[prev] ^ K[prev]), SBox(P[curr] ^ K_guess)).
    Requires known or candidate key for the previous byte.
    """
    def __init__(self, prev_byte_idx: int, prev_key: int):
        super().__init__(f"HD(SBox_{prev_byte_idx}, SBox_curr)")
        self.prev_byte_idx = prev_byte_idx
        self.prev_key = prev_key

    def generate_hypotheses(self, plaintexts: np.ndarray, byte_idx: int) -> np.ndarray:
        p_prev = plaintexts[:, self.prev_byte_idx]
        prev_sbox = SBOX[p_prev ^ self.prev_key]  # (N,)
        
        p_curr = plaintexts[:, byte_idx]
        guesses = np.arange(256, dtype=np.uint8)
        curr_xor = p_curr[:, None] ^ guesses[None, :]
        curr_sbox = SBOX[curr_xor]  # (N, 256)
        
        diff = prev_sbox[:, None] ^ curr_sbox
        return HW_LUT[diff]


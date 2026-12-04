"""
Central project paths. All data / output locations are resolved relative to the
project root, so scripts work regardless of the current working directory.
"""
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TRACES_PATH = os.path.join(DATA_DIR, "trace_set_10k.npy")
PLAINTEXTS_PATH = os.path.join(DATA_DIR, "plaintext_new.txt")
OVERVIEW_TRACE_PATH = os.path.join(DATA_DIR, "overview_trace.npy")

FIRMWARE_DIR = os.path.join(PROJECT_ROOT, "target_firmware", "tiny-AES-c")
AES_C_SOURCE_PATH = os.path.join(FIRMWARE_DIR, "aes.c")
HARNESS_DIR = os.path.join(PROJECT_ROOT, "target_firmware", "m0_harness")
FIRMWARE_BUILD_DIR = os.path.join(PROJECT_ROOT, "target_firmware", "build")


def firmware_elf_path(opt: str = "O2") -> str:
    """Path of the compiled Cortex-M0 tiny-AES-c image for a GCC optimisation level."""
    return os.path.join(FIRMWARE_BUILD_DIR, f"tiny_aes_m0_{opt}.elf")

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CALIBRATION_RESULTS_DIR = os.path.join(RESULTS_DIR, "calibration")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
PROFILES_DIR = os.path.join(PROJECT_ROOT, "profiles")


def resolve_data_path(path: str) -> str:
    """Return `path` if it exists, otherwise the file of the same name in data/."""
    if os.path.exists(path):
        return path
    candidate = os.path.join(DATA_DIR, os.path.basename(path))
    return candidate if os.path.exists(candidate) else path

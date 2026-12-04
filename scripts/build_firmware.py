"""
Compile the real tiny-AES-c source for ARM Cortex-M0 (Thumb-1) so the emulator can
run the actual firmware instead of a hand-written assembly snippet.

Requires the Arm GNU toolchain (arm-none-eabi-gcc) on PATH.

Usage (from the project root):
    python scripts/build_firmware.py            # default -O2
    python scripts/build_firmware.py --opt Os

Outputs (target_firmware/build/):
    tiny_aes_m0_<OPT>.elf   linked firmware image loaded by the emulator
    tiny_aes_m0_<OPT>.lst   disassembly listing (for inspection)
"""
import argparse
import os
import shutil
import subprocess
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)

from framework.paths import FIRMWARE_DIR, FIRMWARE_BUILD_DIR, HARNESS_DIR, firmware_elf_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--opt", default="O2", help="GCC optimisation level without the dash (default: O2)")
    args = ap.parse_args()

    gcc = shutil.which("arm-none-eabi-gcc")
    objdump = shutil.which("arm-none-eabi-objdump")
    if not gcc:
        sys.exit("arm-none-eabi-gcc not found on PATH (install the Arm GNU Toolchain).")

    os.makedirs(FIRMWARE_BUILD_DIR, exist_ok=True)
    elf = firmware_elf_path(args.opt)

    cmd = [
        gcc,
        "-mcpu=cortex-m0", "-mthumb", f"-{args.opt}",
        "-ffreestanding", "-nostdlib", "-fno-builtin",
        "-ffunction-sections", "-fdata-sections",
        # Configure tiny-AES-c exactly as used: AES-128, ECB encryption only.
        "-DAES128=1", "-DECB=1", "-DCBC=0", "-DCTR=0",
        "-I", FIRMWARE_DIR,
        "-T", os.path.join(HARNESS_DIR, "cortex_m0.ld"),
        "-Wl,--gc-sections", "-Wl,--undefined=sca_set_key", "-Wl,--undefined=sca_encrypt",
        "-Wl,--undefined=sca_halt",
        os.path.join(FIRMWARE_DIR, "aes.c"),
        os.path.join(HARNESS_DIR, "harness.c"),
        "-o", elf,
    ]
    print("Compiling:", " ".join(os.path.basename(c) if os.path.isabs(c) else c for c in cmd))
    subprocess.run(cmd, check=True)
    print(f"Built {os.path.relpath(elf, PROJECT_ROOT)}")

    if objdump:
        lst = elf[:-4] + ".lst"
        with open(lst, "w", encoding="utf-8") as f:
            subprocess.run([objdump, "-d", "-S", elf], stdout=f, check=True)
        print(f"Disassembly  {os.path.relpath(lst, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

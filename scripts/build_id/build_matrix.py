"""
Compile tiny-AES-c (unchanged source, same harness and flags as scripts/build_firmware.py)
with every available arm-none-eabi-gcc version and optimisation level, so the timing
signature of each build can be compared with the measured device.

Compilers are looked up in E:/PG/Model/toolchains/xpack-*/bin plus the gcc on PATH and the
PlatformIO gcc 7.2.1, if present.

Run from the project root:
    python scripts/build_id/build_matrix.py [--opts O1 O2 O3 Os Og]
Outputs: target_firmware/build/matrix/tinyaes_gcc<ver>_<opt>.elf
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from framework.paths import FIRMWARE_DIR, FIRMWARE_BUILD_DIR, HARNESS_DIR

TOOLCHAIN_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "toolchains"))
PIO_GCC = os.path.expanduser("~/.platformio/packages/toolchain-gccarmnoneeabi/bin/arm-none-eabi-gcc.exe")


def find_compilers():
    found = {}
    cands = glob.glob(os.path.join(TOOLCHAIN_ROOT, "xpack-*", "bin", "arm-none-eabi-gcc.exe"))
    for extra in (shutil.which("arm-none-eabi-gcc"), PIO_GCC):
        if extra and os.path.exists(extra):
            cands.append(extra)
    for gcc in cands:
        ver = subprocess.run([gcc, "-dumpversion"], capture_output=True, text=True).stdout.strip()
        found.setdefault(ver, gcc)
    return dict(sorted(found.items(), key=lambda kv: [int(x) for x in kv[0].split(".")]))


def build(gcc, ver, opt, out_dir):
    elf = os.path.join(out_dir, f"tinyaes_gcc{ver}_{opt}.elf")
    cmd = [gcc, "-mcpu=cortex-m0", "-mthumb", f"-{opt}",
           "-ffreestanding", "-nostdlib", "-fno-builtin",
           "-ffunction-sections", "-fdata-sections",
           "-DAES128=1", "-DECB=1", "-DCBC=0", "-DCTR=0",
           "-I", FIRMWARE_DIR, "-T", os.path.join(HARNESS_DIR, "cortex_m0.ld"),
           "-Wl,--gc-sections", "-Wl,--undefined=sca_set_key", "-Wl,--undefined=sca_encrypt",
           "-Wl,--undefined=sca_halt",
           os.path.join(FIRMWARE_DIR, "aes.c"), os.path.join(HARNESS_DIR, "harness.c"), "-o", elf]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  FAILED gcc {ver} -{opt}: {r.stderr.strip()[:200]}")
        return None
    return elf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opts", nargs="+", default=["O1", "O2", "O3", "Os", "Og"])
    args = ap.parse_args()
    out_dir = os.path.join(FIRMWARE_BUILD_DIR, "matrix")
    os.makedirs(out_dir, exist_ok=True)
    comps = find_compilers()
    print("Compilers:", ", ".join(comps))
    n = 0
    for ver, gcc in comps.items():
        for opt in args.opts:
            if build(gcc, ver, opt, out_dir):
                n += 1
    print(f"Built {n} firmware images in {os.path.relpath(out_dir, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

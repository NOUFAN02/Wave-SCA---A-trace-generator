"""
Firmware image loading for the trace-synthesis tool.

Supported formats:
  .elf               segments + symbol table (recommended: functions/buffers by name)
  .hex / .ihex       Intel HEX (addresses only, no symbols)
  .bin               raw binary placed at a user-given base address (no symbols)
"""
import os
from dataclasses import dataclass, field
from typing import Dict, List

from framework.firmware.elf_loader import Segment, Symbol, load_elf


@dataclass
class FirmwareImage:
    path: str
    format: str
    segments: List[Segment]
    symbols: Dict[str, Symbol] = field(default_factory=dict)

    def resolve(self, spec) -> int:
        """Address of a symbol name, or of a numeric literal such as '0x20000100' / 4096."""
        if isinstance(spec, int):
            return spec
        spec = str(spec).strip()
        if spec in self.symbols:
            return self.symbols[spec].address
        try:
            return int(spec, 0)
        except ValueError:
            hint = "" if self.symbols else f" ({self.format} files have no symbols - use a numeric address)"
            raise KeyError(f"'{spec}' is neither a symbol of {os.path.basename(self.path)} nor an address{hint}")

    def size_of(self, spec) -> int:
        """Size of a data symbol (0 if unknown / numeric address)."""
        return self.symbols[spec].size if isinstance(spec, str) and spec in self.symbols else 0


def parse_intel_hex(text: str) -> List[Segment]:
    """Parse Intel HEX text into contiguous segments."""
    chunks: Dict[int, bytearray] = {}
    upper = 0
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if not line.startswith(":"):
            raise ValueError(f"Intel HEX line {lineno}: missing ':'")
        rec = bytes.fromhex(line[1:])
        count, addr, rtype, data = rec[0], int.from_bytes(rec[1:3], "big"), rec[3], rec[4:4 + rec[0]]
        if (sum(rec) & 0xFF) != 0:
            raise ValueError(f"Intel HEX line {lineno}: bad checksum")
        if rtype == 0x00:
            start = upper + addr
            # append to an existing chunk that ends exactly here, else start a new one
            for base, buf in chunks.items():
                if base + len(buf) == start:
                    buf.extend(data)
                    break
            else:
                chunks[start] = bytearray(data)
        elif rtype == 0x01:
            break
        elif rtype == 0x02:
            upper = int.from_bytes(data, "big") << 4
        elif rtype == 0x04:
            upper = int.from_bytes(data, "big") << 16
        # 0x03 / 0x05 (start address records) are not needed
    return [Segment(base, bytes(buf), len(buf)) for base, buf in sorted(chunks.items())]


def load_firmware(path: str, base_address: int = 0x0) -> FirmwareImage:
    """Load a firmware image (.elf, .hex/.ihex or .bin)."""
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as f:
        head = f.read(4)
    if head == b"\x7fELF" or ext == ".elf":
        segments, symbols = load_elf(path)
        return FirmwareImage(path, "elf", segments, symbols)
    if ext in (".hex", ".ihex"):
        with open(path, "r", encoding="ascii") as f:
            return FirmwareImage(path, "hex", parse_intel_hex(f.read()))
    if ext == ".bin":
        with open(path, "rb") as f:
            data = f.read()
        return FirmwareImage(path, "bin", [Segment(base_address, data, len(data))])
    raise ValueError(f"Unsupported firmware format: {path} (use .elf, .hex or .bin)")

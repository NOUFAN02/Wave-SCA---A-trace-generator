"""Minimal ELF32 little-endian reader: loadable segments and the symbol table."""
import struct
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Segment:
    vaddr: int      # run-time address (where the emulator places the bytes)
    data: bytes     # file contents (p_filesz bytes)
    memsz: int      # size in memory (>= len(data); remainder is zero-filled)


@dataclass
class Symbol:
    address: int
    size: int


def load_elf(path: str):
    """Return (segments, symbols) of a 32-bit little-endian ELF file."""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"\x7fELF" or blob[4] != 1 or blob[5] != 1:
        raise ValueError(f"{path}: not a 32-bit little-endian ELF file")

    (e_phoff, e_shoff) = struct.unpack_from("<II", blob, 0x1C)
    (e_phentsize, e_phnum, e_shentsize, e_shnum) = struct.unpack_from("<HHHH", blob, 0x2A)

    segments: List[Segment] = []
    for i in range(e_phnum):
        p_type, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz = struct.unpack_from(
            "<IIIIII", blob, e_phoff + i * e_phentsize)
        if p_type == 1 and p_memsz:  # PT_LOAD
            segments.append(Segment(p_vaddr, blob[p_offset:p_offset + p_filesz], p_memsz))

    sections = [struct.unpack_from("<IIIIIIIIII", blob, e_shoff + i * e_shentsize)
                for i in range(e_shnum)]
    symbols: Dict[str, Symbol] = {}
    for sh in sections:
        sh_type, sh_offset, sh_size, sh_link, sh_entsize = sh[1], sh[4], sh[5], sh[6], sh[9]
        if sh_type != 2:  # SHT_SYMTAB
            continue
        str_off = sections[sh_link][4]
        for off in range(sh_offset, sh_offset + sh_size, sh_entsize or 16):
            st_name, st_value, st_size = struct.unpack_from("<III", blob, off)
            if not st_name:
                continue
            end = blob.index(b"\x00", str_off + st_name)
            name = blob[str_off + st_name:end].decode("ascii", "replace")
            symbols[name] = Symbol(st_value & ~1, st_size)  # clear Thumb bit
    return segments, symbols

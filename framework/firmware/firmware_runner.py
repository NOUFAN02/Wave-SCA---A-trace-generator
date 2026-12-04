"""
Generic Cortex-M0 firmware runner for the trace-synthesis tool.

Runs any function of a firmware image in the cycle-accurate emulator:
  - code/data segments are mapped at their load addresses, plus SRAM for stack/variables
  - the called function returns to a private halt address, which stops emulation
  - memory outside the image (e.g. peripheral registers) is mapped on first access and
    reported, since peripherals are NOT emulated (reads return 0 / last written value)
  - RAM can be snapshotted after a setup call (e.g. key expansion) and restored per trace
"""
from typing import Any, Dict, List, Optional, Set

import unicorn
from unicorn.arm_const import UC_ARM_REG_PC

from framework.firmware.cortex_m0_emulator import CortexM0Emulator
from framework.firmware.firmware_image import FirmwareImage

PAGE = 0x1000
HALT_ADDRESS = 0x1FFFF000            # private page holding the return target
REG_ARGS = ("r0", "r1", "r2", "r3")


def _page_down(a: int) -> int:
    return a & ~(PAGE - 1)


def _page_up(a: int) -> int:
    return (a + PAGE - 1) & ~(PAGE - 1)


class FirmwareRunner:
    def __init__(self, image: FirmwareImage, ram_base: int = 0x20000000, ram_size: int = 0x10000,
                 stack_top: Optional[int] = None, max_instructions: int = 10_000_000):
        self.image = image
        self.max_instructions = max_instructions
        self.stack_top = stack_top if stack_top is not None else ram_base + ram_size
        self.emulator = CortexM0Emulator()
        self.uc = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_THUMB | unicorn.UC_MODE_MCLASS)
        self.auto_mapped: Set[int] = set()
        self.peripheral_accesses: Set[int] = set()

        pages = set()
        for seg in image.segments:
            pages.update(range(_page_down(seg.vaddr), _page_up(seg.vaddr + seg.memsz), PAGE))
        pages.update(range(_page_down(ram_base), _page_up(ram_base + ram_size), PAGE))
        if HALT_ADDRESS in pages:
            raise ValueError("Firmware occupies the emulator's halt page 0x1FFFF000")
        pages.add(HALT_ADDRESS)
        self._map_pages(sorted(pages))

        for seg in image.segments:
            self.uc.mem_write(seg.vaddr, seg.data + b"\x00" * (seg.memsz - len(seg.data)))
        self.uc.mem_write(HALT_ADDRESS, b"\xfe\xe7")  # b . (never reached: emulation stops here)

        self.uc.hook_add(unicorn.UC_HOOK_MEM_READ_UNMAPPED | unicorn.UC_HOOK_MEM_WRITE_UNMAPPED,
                         self._on_unmapped)
        self._snapshot: Optional[List] = None

    # ------------------------------------------------------------------ memory
    def _map_pages(self, pages: List[int]) -> None:
        i = 0
        while i < len(pages):
            j = i
            while j + 1 < len(pages) and pages[j + 1] == pages[j] + PAGE:
                j += 1
            self.uc.mem_map(pages[i], pages[j] + PAGE - pages[i])
            i = j + 1

    def _on_unmapped(self, uc, access, address, size, value, user_data) -> bool:
        page = _page_down(address)
        if page not in self.auto_mapped:
            uc.mem_map(page, PAGE)
            self.auto_mapped.add(page)
        self.peripheral_accesses.add(address)
        return True

    def write(self, target, data: bytes) -> None:
        self.uc.mem_write(self.image.resolve(target), bytes(data))

    def read(self, target, length: int) -> bytes:
        return bytes(self.uc.mem_read(self.image.resolve(target), length))

    def snapshot(self) -> None:
        """Remember the current memory AND register contents (restored by restore())."""
        self._snapshot = [(start, bytes(self.uc.mem_read(start, end - start + 1)))
                          for start, end, _perm in self.uc.mem_regions()]
        self._context = self.uc.context_save()

    def restore(self) -> None:
        """Return to the snapshot state, so every trace starts from identical memory and registers."""
        if self._snapshot is None:
            raise RuntimeError("snapshot() was never called")
        for start, data in self._snapshot:
            self.uc.mem_write(start, data)
        self.uc.context_restore(self._context)

    # ------------------------------------------------------------------ execution
    def call(self, function, args: Optional[Dict[str, Any]] = None, record: bool = True) -> List[Dict[str, Any]]:
        """
        Call `function` (symbol or address). args maps r0-r3 to a symbol name, address or int.
        Returns the execution log (cycle-accurate) when record=True.
        """
        entry = self.image.resolve(function)
        regs = {"sp": self.stack_top, "lr": HALT_ADDRESS | 1}
        for reg, val in (args or {}).items():
            if reg not in REG_ARGS:
                raise ValueError(f"argument register must be one of {REG_ARGS}, got {reg}")
            regs[reg] = self.image.resolve(val)
        log = self.emulator.execute(self.uc, entry, HALT_ADDRESS, regs, record=record,
                                    max_instructions=self.max_instructions)
        if (self.uc.reg_read(UC_ARM_REG_PC) & ~1) != HALT_ADDRESS:
            raise RuntimeError(f"{function} did not return within {self.max_instructions:,} instructions "
                               "(endless loop, waiting on a peripheral, or an interrupt-driven design?)")
        return log

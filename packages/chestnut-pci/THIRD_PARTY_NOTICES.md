# Third-party notices

Chestnut's own source is licensed under the MIT license in [LICENSE](LICENSE). Python files carry no
per-file copyright, SPDX, or provenance headers; attribution for code derived from or vendored from
other projects is recorded here instead. Keep this file in sync when adapting new upstream code.

## TinyGrad

Portions of the following files are derived from [TinyGrad](https://github.com/tinygrad/tinygrad) at
commit `f5b17be` (`f5b17be341e75005a4129859b40323e1fe7c6181`). For these files TinyGrad is only
an external development oracle and reference; they do not import it.

Derived files and their TinyGrad sources (paths relative to the TinyGrad repository):

- `packages/chestnut-pci/src/chestnut_pci/mmio.py`: `tinygrad/runtime/support/system.py`
- `packages/chestnut-pci/src/chestnut_pci/pci.py`: `tinygrad/runtime/support/system.py`
- `packages/chestnut-pci/src/chestnut_pci/usb_session.py`: `tinygrad/runtime/support/usb.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_boot.py`:
  `tinygrad/runtime/support/am/amdev.py`, `ip.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_compiler.py`:
  `tinygrad/runtime/support/compiler_amd.py`, `elf.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_discovery.py`:
  `tinygrad/runtime/support/am/amdev.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_firmware.py`:
  `tinygrad/runtime/support/am/amdev.py` (and AMD linux-firmware, see below)
- `packages/chestnut-runtime/src/chestnut_runtime/amd_gfx.py`: `tinygrad/runtime/support/am/ip.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_gmc.py`: `tinygrad/runtime/support/am/ip.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_hdp.py`: `tinygrad/runtime/ops_amd.py`,
  `tinygrad/runtime/autogen/am/regs.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_matmul.py`: `tinygrad/runtime/ops_amd.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_mqd.py`: `tinygrad/runtime/ops_amd.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_page_tables.py`:
  `tinygrad/runtime/support/am/amdev.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_persistent_vector.py`:
  `tinygrad/runtime/ops_amd.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_pm4.py`: `tinygrad/runtime/ops_amd.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_queue.py`: `tinygrad/runtime/ops_amd.py`,
  `tinygrad/runtime/support/am/ip.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_recovery.py`: `tinygrad/runtime/ops_amd.py`,
  `tinygrad/runtime/support/am/ip.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_reset.py`:
  `tinygrad/runtime/support/am/ip.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_sdma.py`: `tinygrad/runtime/ops_amd.py`,
  `tinygrad/runtime/support/am/ip.py`, `tinygrad/runtime/support/usb.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_smu.py`:
  `tinygrad/runtime/support/am/ip.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_state.py`:
  `tinygrad/runtime/support/am/amdev.py`, `ip.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_tlb.py`: `tinygrad/runtime/support/am/ip.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_vector.py`: `tinygrad/runtime/ops_amd.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_vm.py`:
  `tinygrad/runtime/support/am/amdev.py`
- `packages/chestnut-runtime/src/chestnut_runtime/amd_wmma.py`: `tinygrad/runtime/ops_amd.py`
- `packages/chestnut-runtime/src/chestnut_runtime/memory.py`: `tinygrad/runtime/support/memory.py`

TinyGrad's NVIDIA driver is also copied in for NVIDIA compute: the 35 files under
`packages/chestnut-runtime/src/chestnut_runtime/_vendor/tinygrad/` come from TinyGrad at commit
`737eab8` (`737eab85027d0bdf6156d9a59ab80dbd75bcb3f7`) and ship in the `chestnut-runtime` wheel with
TinyGrad's licence beside them as `_vendor/TINYGRAD_LICENSE`. The copy is modified. Its generated
definition modules (`tinygrad/runtime/autogen/libc.py`, `mesa.py`, `nv.py`, `nv_570.py`, `pci.py`
and `vfio.py`) are trimmed to the definitions listed in `_vendor/tinygrad.keep` and those they
reference, in TinyGrad's order and text. `_vendor/tinygrad.patch` removes import lines from
`tinygrad/__init__.py` and `tinygrad/runtime/support/system.py`, and adds
`tinygrad/runtime/support/nv/program.py`, which holds `TinyELF` from `tinygrad/renderer/__init__.py`
and `nv_flags`, `QMD` and `NVProgramData` from `tinygrad/runtime/ops_nv.py`, with three changes
marked `chestnut:`. Every other file is TinyGrad's, unchanged. `scripts/vendor_tinygrad.py`
reproduces the copy byte for byte from a TinyGrad checkout at that commit plus those two files, and
`_vendor/tinygrad.manifest` records each file's upstream and copy sha256; only
`chestnut_runtime/nv_tinygrad.py` makes the copy importable. The copied, trimmed and changed files
stay under TinyGrad's MIT licence, below.

TinyGrad license (MIT):

```text
Copyright (c) 2024, the tiny corp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## AMD linux-firmware

`amd_firmware.py` also derives from AMD's
[linux-firmware](https://gitlab.com/kernel-firmware/linux-firmware) repository at commit
`0a6871b19abf5d6e024b5d208b101ae53e7fa0de`. AMD firmware binaries have their own provenance and
license terms (see `LICENSE.amdgpu` and `WHENCE` in that repository); they are not covered by the
Chestnut MIT license.

## nanoGPT

The files in `examples/nanogpt/` other than `chestnut_nanogpt.py` are vendored from
[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) at commit `3adf61e`
(Copyright (c) 2022 Andrej Karpathy, MIT License; full text in
`examples/nanogpt/LICENSE` in the repository):

- `examples/nanogpt/model.py`: vendored unmodified from `model.py`.
- `examples/nanogpt/configurator.py`: vendored unmodified from `configurator.py`.
- `examples/nanogpt/config/train_shakespeare_char.py`: vendored unmodified from
  `config/train_shakespeare_char.py`.
- `examples/nanogpt/train.py`: vendored from `train.py` with one changed line (line 109) so that
  autocast runs on Chestnut: `device_type = 'cuda' if 'cuda' in device else 'chestnut' if
  'chestnut' in device else 'cpu'`. `tests/unit/test_vendored_nanogpt.py` checks the file against
  nanoGPT's sha256 with that line restored.

## ml-engineering (MAMF finder)

`scripts/mamf/mamf-finder.py` is vendored from
[stas00/ml-engineering](https://github.com/stas00/ml-engineering) at commit `7956c86`
(`compute/accelerator/benchmarks/mamf-finder.py`, by Stas Bekman and the contributors its docstring
credits), with the changes in `scripts/mamf/chestnut.patch` applied so that it runs on Chestnut.
Upstream distributes it under
[Attribution-ShareAlike 4.0 International](https://github.com/stas00/ml-engineering/blob/master/LICENSE-CC-BY-SA),
and the vendored file and the patch stay under that licence, not Chestnut's MIT licence.

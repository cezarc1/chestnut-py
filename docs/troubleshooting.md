# Troubleshooting

## Start with `chestnut-doctor`

Run `chestnut-doctor` (shipped by `chestnut-runtime`, with automatic `chestnut-py` plugin checks when PyTorch is installed; also runnable via `python -m chestnut_runtime` or `python -m chestnut_py`) first to inspect Python/PyTorch versions, C++ compiler and Ninja availability, `libusb`, AMD COMGR + gfx1200 device libraries, `~/.cache/chestnut/firmware/`, passive USB discovery, cross-process device lock state, and whether the dock's PCIe slot holds a card (`pcie_slot`) without claiming the GPU:

```bash
uv run chestnut-doctor
uv run chestnut-doctor --fetch-firmware   # populate missing gfx1200 cold-start firmware blobs
uv run chestnut-doctor --smoke            # open GPU, run an on-device check, and verify clean exit
uv run chestnut-doctor --telemetry        # report link quality, link errors, power, and temperature (also while a job runs)
uv run chestnut-smi                       # the same readings as an nvidia-smi table (also while a job runs)
uv run chestnut-doctor --recover          # run guarded Level-1 GPU crash recovery
uv run chestnut-doctor --reset-bridge     # pulse FT230X CBUS2 to reset ASM2464PD + recover/cold-boot GPU
uv run chestnut-doctor --uart             # capture a non-blocking 921,600-baud FT230X debug UART snapshot
```

Pass `--json` to any of these commands for structured diagnostics to attach to a bug report.

## Import reports another PrivateUse1 backend

`PrivateUse1` registration is process-global. If another package has renamed it, `import chestnut_py` fails explicitly. Run Chestnut in a fresh process without that other backend registered; do not monkeypatch the backend name.

## MPS backward hits an autograd assertion when Chestnut is installed

Because `import torch` autoloads `chestnut` by default via `torch.backends`, `PrivateUse1` becomes PyTorch's active accelerator, which causes standalone MPS backward passes in the same process to hit PyTorch's single-accelerator autograd assertion (`opt_ready_stream && opt_parent_stream`). Run standalone MPS scripts with `TORCH_DEVICE_BACKEND_AUTOLOAD=0` or `CHESTNUT_AUTOLOAD=0` (`examples/nanogpt/chestnut_nanogpt.py train-mps` sets `TORCH_DEVICE_BACKEND_AUTOLOAD=0` automatically via re-exec).

## No adapter is discovered, `DeviceBusyError`, or `libusb_claim_interface` fails

- Verify 12V ATX/PCIe power to both the GPU and Chestnut, and ensure the USB-C cable is plugged into Chestnut's **primary USB-C data port** (`ioreg -p IOUSB -w 0` should list `0x3801:0x0001` / `custom ...`, not just `FT230X Basic UART` from the secondary debug USB-C port).
- `TinyGPU.app` / `DriverKit` is not used for Chestnut (`libusb` talks directly to `IOUSBHostDevice`); if using a DIY stock ASM2464PD board instead of an official Chestnut, verify it has been flashed with `tinygrad/asm2464pd-firmware` (`0x3801:0x0001`).
- `MemoryContext.open()` acquires a non-blocking `fcntl.flock` lock on `~/.cache/chestnut/devices/<stable_id>.lock` (override directory via `CHESTNUT_LOCK_DIR`). If another process currently owns the dock, `MemoryContext.open()` immediately raises `DeviceBusyError` naming the owning `pid`, command line, and start timestamp without disturbing the live owner (`chestnut-doctor` reports `device_lock` passively). Stop or wait for that owning process before retrying. The one exception is a holder that is only taking a reading (`chestnut-smi`, `chestnut-doctor --telemetry`): it is gone within about a tenth of a second, so `MemoryContext.open()` waits up to one second for it instead of failing. To look at a device a job is using, run `chestnut-smi` or `chestnut-doctor --telemetry`; neither takes a busy device from its owner.
- Use only one memory context per dock and never run hardware tests in parallel. The required test form is `-n 0` with `CHESTNUT_RUN_HARDWARE_TESTS=1`.
- If the `ASM2464PD` bridge itself is wedged and the secondary FT230X debug USB-C cable is connected, run `uv run chestnut-doctor --reset-bridge` (which verifies the factory Chestnut FT230X `CBUS1=GPIO, CBUS2=GPIO` EEPROM and pulses `CBUS2` in software to reboot `ASM2464PD` and recover/cold-boot the GPU without power-cycling the ATX PSU).

Do not insert kernel modules or flash firmware as an incidental fix.

## Crashed (`kill -9`) processes, stale `VMID0` roots, and automatic self-healing

`MemoryContext.open()` stamps `CHESTNUT_SCRATCH5_MAGIC` (`0x43485354`) into `GC` `SCRATCH_REG5` and marks `~/.cache/chestnut/devices/<stable_id>.lock` dirty while active, clearing both on a clean `close()`. If a previous process died via `SIGKILL` (`kill -9`), segfault, or a timeout, the OS kernel automatically releases the `flock` file lock while leaving `dirty=True`, `SCRATCH_REG5 == 0x43485354`, or Chestnut-owned `VMID0` root slots (`PDB2[160]`, `PDB2[162]`, `PDB2[163]`) populated.

By default (`auto_recover=True`), the next `MemoryContext.open()` (or `uv run chestnut-doctor --recover` / `chestnut_runtime.recover_device()`) automatically runs guarded 4-step Level-1 recovery (`amd_recovery.py`) before mapping new memory:
1. Halts and soft-resets `SDMA0` (`GRBM_SOFT_RESET` bit `23`) via `NBIF` SMN indirect MMIO.
2. Deactivates banked `ME1/PIPE0/QUEUE0` compute HQDs and waits for `CP_STAT == 0` and `GRBM_STATUS.GUI_ACTIVE == 0` (aborting before touching page tables if a shader wave is irrecoverably hung in silicon).
3. Clears `GC` and `MMHUB` protection faults, resets `SCRATCH_REG6 = 0`, reloads/resets `MEC` only if unhealthy, and restores automatic `MP1` SMU clocks.
4. Zeroes only Chestnut's owned `VMID0` root entries (`160, 162, 163`), preserves firmware/boot roots (`0`, `511`), re-initializes `GCVM`, flushes `MMHUB` and `GCVM` TLBs, and restores `SCRATCH_REG5` (`ctx.recovered_on_open` is `True`).

Pass `MemoryContext.open(auto_recover=False)` when you want dirty hardware state to raise `MemoryContextError` instead of healing automatically. If a hung shader wave blocks HQD deactivation (`DeviceRecoveryError`) or the USB link drops (`DeviceDisconnectedError`), run `uv run chestnut-doctor --reset-bridge` (if the FT230X debug cable is attached) or power-cycle the dock; after a cold power cycle, `MemoryContext.open()` performs standalone `gfx1200` cold-start bring-up (`pci.py` + `amd_boot.py`) automatically from `~/.cache/chestnut/firmware/`. A poisoned context object is never reused in-process.

## `MemoryContextLiveAllocationsError`

The context still owns storage referenced by tensors, models, optimizers, or autograd graphs. Delete those objects before closing it. In particular, a non-detached `.cpu()` result can keep the source graph alive; use an explicit detached readback when appropriate:

```python
actual = result.detach().cpu()
del result, device_inputs, model, optimizer
context.close()
```

## A context is poisoned after a dispatch, flush, or teardown failure

This is a safety boundary, not a recoverable status flag. Do not allocate, free, dispatch, or reuse its addresses. Read the original exception first; later cleanup errors can mask it. Close processes and reinitialize the device before opening a new context. The implementation deliberately retains resources whose safety cannot be proven rather than risking use-after-free.

## COMGR cannot be loaded or cannot compile gfx1200 kernels

On macOS, install the one library the [README quickstart](../README.md#quickstart-pass-this-to-your-agent) downloads (it needs Homebrew's `zstd`); no other ROCm files are needed there. On Linux, install AMD COMGR with matching gfx1200 device libraries. The loader checks `/opt/homebrew/lib/libamd_comgr.dylib`, `/usr/local/lib/libamd_comgr.dylib`, the system loader, and `$ROCM_PATH/lib/libamd_comgr.dylib`. Set `ROCM_PATH` to the correct installation prefix if necessary. A library that loads but lacks gfx1200 support is not sufficient.

## The C++ extension will not build or loads against the wrong torch version

Install a C++ toolchain and Ninja, and check that the same Python environment is used to install and run the package. Each Python and torch version gets its own cached build, so an upgrade rebuilds automatically. If a build is corrupt, clear only the affected generated extension cache after recording its path; never reuse a binary built against another torch version. The current host compatibility checks cover torch 2.15.0, but this does not guarantee every torch feature or release.

## An operation or dtype raises `Could not run` or a Chestnut support error

This is intentional: unsupported operations never silently run on CPU. Check the [operator, dtype, and transfer matrix](compatibility.md). Device-to-device strided/dtype-converting copies, additional streams, `non_blocking=True` transfers, and event `elapsed_time` are currently unsupported. Normal event record/query/wait/synchronize is supported.

## Random values differ from CPU random values

Chestnut uses its own counter-based GPU generator. Matching seeds reproduce the same Chestnut sequence, not a CPU or Philox sequence. Use `torch.chestnut.manual_seed_all`, an explicit `torch.Generator(device="chestnut")`, or the 16-byte state snapshot APIs. Unsupported random operators and non-FP32 random outputs fail explicitly.

## Execution is slow or a dispatch times out

The generic correctness-first kernels are not a practical full-model performance claim. Queue recycling and GC visibility flushes add host overhead, and large direct convolutions can be slow. A timeout means the bounded completion wait failed; do not treat it as a successful result or hide it by removing the timeout. Lazy PyTorch initialization (`import torch` + `device="chestnut"`, or `torch.chestnut.init()`) defaults to `CHESTNUT_TIMEOUT=60.0` s and `CHESTNUT_HIGH_PERFORMANCE=1`; low-level `MemoryContext.open()` retains a `1.0` s default wait unless passed `timeout=60.0` (the nanoGPT benchmark's `--timeout`). After a timeout the context is quarantined in-process, and the next `MemoryContext.open()` runs automatic Level-1 recovery (`auto_recover=True`; see the crashed-process section above). Preserve the complete serial log for diagnosis. `MemoryContext.open` pins the memory, fabric, SoC and GFX clocks to their highest DPM frequencies through the SMU (as TinyGrad's AM driver does), exposes them as `context.clock_frequencies`, and raises if the SMU refuses; `close()` (and Level-1 post-crash recovery on the next open) returns them to the SMU's automatic range, and `high_performance=False` (or `CHESTNUT_HIGH_PERFORMANCE=0` under lazy init) neither pins nor restores. In the SMU's automatic range a 2048³ BF16 matmul runs at about 0.7× its pinned speed; see [SMU clocks](compatibility.md#smu-clocks).

## Checking link quality, power, and temperature

`chestnut-doctor --telemetry` takes one reading of the whole path. If the device is free it opens the card without pinning its clocks, reads, and closes it; if a job is using the device it asks that job for the reading instead (see [Watching a running job](#watching-a-running-job-chestnut-smi)). It prints the readings from the cable to the card, then what it concludes from them:

```text
[OK]   telemetry: USB SuperSpeedPlus 10/20 Gbps | slot Gen3 x2 of Gen3 x4 | GPU 20 W of 132 W, 46 C hotspot, 21% busy, 701 MHz | VRAM 0.0 of 8.0 GiB allocated
       | USB: SuperSpeedPlus 10/20 Gbps (dock firmware 8516b768-CLEAN)
       | Bridge: PCIe link up (state 0x78)
       | Slot: card present, link Gen3 x2 of Gen3 x4; card link Gen5 x16
       | GPU: 20 W of 132 W limit; edge 43 C, hotspot 46 C, memory 63 C; 21% busy, memory 1% busy; 701 MHz, memory 996 MHz; fan 0% (0 rpm)
       | VRAM: 0.00 GiB allocated, 0.00 GiB cached, 7.95 GiB total
       | Link errors: none logged
       | note: Slot link trained at Gen3 x2 of a possible Gen3 x4; at 15.8 Gbps it is faster than the USB link if that runs at 9.7 Gbps and slower if it runs at 19.4 Gbps, and this host does not report which
```

Each conclusion is a finding with a code, which `--json` reports under `telemetry.findings`. Under `--telemetry`, an `error` finding makes the doctor exit 1; plain `--smoke` shows findings in its telemetry line but never fails on them, because it has not cleared the flags and cannot tell old errors from new. A `warning` is shown as `[warn]` and exits 0; a note (`info` in the JSON) is context.

| Finding | Severity | What it means | What to do |
| --- | --- | --- | --- |
| `usb_not_superspeed` | warning | The USB link negotiated 480 Mbps or slower. Everything works, slowly. | Use the dock's primary USB-C port with a cable rated for 10 Gbps or better, plugged straight into the computer. |
| `bridge_link_down` | error | The bridge's own link state says its PCIe side is not up. | Check that a card is seated in the dock, that every power connector on the card is plugged in, and that the dock has power. |
| `slot_link_down` | error | The slot's port reports no link, so no card is answering. | Check that a card is seated in the dock, that every power connector on the card is plugged in, and that the dock has power. |
| `slot_empty` | error | The slot link is up, but no device function answers behind it. | Reseat the card; if it persists, power-cycle the dock. |
| `slot_not_enumerated` | note | The dock has not been set up since it powered on, so the slot could not be inspected without changing it. Seen when the card could not be opened (in practice it is what a failed open reports, since the fallback does not set the dock up) and in a plain `chestnut-doctor` run before anything has opened the dock since it powered on. | Fix whatever stopped the open, then run again; for a plain run, `--smoke` or `--telemetry` opens the card and inspects the slot. |
| `slot_link_downgraded` | note or warning | The slot link trained slower or narrower than both ends support. A note while it is still faster than the USB link, or when the host cannot tell a 10 Gbps USB link from a 20 Gbps one and the answer depends on which; a warning once it is known to be the narrowest part of the path. | Reseat the card in the dock and check its power connectors. |
| `pci_link_errors` | warning or error | A function on the path has link-error flags set. An error if any is uncorrectable. | Reseat the card and the USB cable, then run `--smoke --telemetry` to see whether errors are still arriving. |
| `gpu_metrics_unavailable` | note or warning | The card's sensor table was not decoded, with the reason. A note when the layout is one nobody has verified (for example an unknown SMU interface version); a warning when the card was asked and the read failed. The link readings are still valid. | For the note: none; report the version if you want it supported. For the warning: read again, and if it keeps failing close the program using the GPU and run `chestnut-doctor --recover`. |
| `power_limited` | note | The card is drawing at least 95 % of its power limit, so the limit is what caps its speed. Normal under full load. | None. |

- **Link-error flags are sticky.** They record that an error happened at least once since they were last cleared, which may have been before the dock was last power-cycled. `--telemetry` only reads them. `--smoke --telemetry` reports what was already set, clears it, runs the smoke workload, and reads again, so its status reflects only errors that arrived during the run.
- **A plain `chestnut-doctor` already checks the cable.** The `usb_adapter` line ends with the negotiated USB speed and turns into a warning on a USB 2.0 link, without opening the device, so it works while a job is running.
- **A plain `chestnut-doctor` also looks at the slot.** The `pcie_slot` line reads the dock alone, the way the fallback below does: it writes nothing, needs no side debug cable, holds the device for a moment under a lock a starting job waits for, and leaves a crash marker on the lock the way it found it. With an empty or unpowered slot it is `[FAIL]` with the fix "Check that a card is seated in the dock, that every power connector on the card is plugged in, and that the dock has power.", and the quickstart is not printed. It reports the slot findings in the table above (not `usb_not_superspeed`, which `usb_adapter` reports, nor `pci_link_errors`, which mean something only next to a clear). While another process holds the device it says so and does not look. `--smoke` and `--telemetry` leave it out, because they report the slot from the opened card.
- **An empty slot names itself.** `--smoke` gives the same fix when the open fails with `PCIe link not up`, and the `PcieLinkError` a first PyTorch call raises carries it as a note under the message.
- **A card Chestnut does not support names itself.** Cards are let in by family: an AMD card (RDNA3 or later) or an NVIDIA card (Ampere, the RTX 30 series, or later). Two have run: the AMD Radeon RX 9060 (gfx1200), and the NVIDIA GeForce RTX 4090 through `chestnut_runtime.open_card_context`, which also gives telemetry in `chestnut-smi` and runs CUDA kernels through `chestnut_runtime.nv_context.NvContext`. Opening the device locates the card first, and a card from any other vendor, or an NVIDIA card older than Ampere, is refused before anything is written to it: the bridges the walk routed to it are put back, the card's command register, link settings, resizable-BAR sizes and BAR addresses are not touched, and the device lock is left the way it was found. Every tool says it the same way, for example `The card in the dock is an NVIDIA card (vendor 0x10DE, device 0x1E07) at 0000:02:00.0, which Chestnut does not support: it needs an AMD card (RDNA3 or later) or an NVIDIA card (Ampere, the RTX 30 series, or later).`, with the fix ``Put an AMD card (RDNA3 or later) or an NVIDIA card (Ampere, the RTX 30 series, or later) in the dock. Tested: the AMD Radeon RX 9060 (gfx1200) and the NVIDIA GeForce RTX 4090. An NVIDIA card also gives telemetry in `chestnut-smi` and runs CUDA kernels through `chestnut_runtime.nv_context.NvContext`. Other cards are refused before anything is written to them.`` PyTorch opens an NVIDIA card instead of refusing it; `MemoryContext.open()` called directly and `chestnut-doctor` say ``This context is the AMD card's; PyTorch opens this card through `chestnut_runtime.open_card_context`, CUDA kernels run on it through `chestnut_runtime.nv_context.NvContext`, and `chestnut-smi` reads its telemetry.``, and `chestnut-smi` reads that card through its firmware. `chestnut-smi` (exit 9, any other card) and `--telemetry` print it in place of `GPU could not be opened`, followed by what the dock alone reports; `--smoke` gives that fix; a first PyTorch call raises `UnsupportedCardError` itself, whose `identity` and `bdf` carry the card's IDs and address. A plain `chestnut-doctor` fails `pcie_slot` with the same text and does not print the quickstart, but only when the dock's bridges are still numbered from an earlier open: it reads the dock without opening the card, so behind unnumbered bridges it sees no card at all. Neither the "seat a card" fix nor `--recover` is suggested for such a card. An AMD card other than the RX 9060 is not refused this way; it fails later in the open, with an error that names `gfx1200`, the one AMD chip whose firmware and register tables are carried. An NVIDIA card that is let in stops at its boot unless it is an Ada card (the RTX 40 series, which shares the RTX 4090's loaders, firmware signature and kernel target): an Ampere card is told it needs NVIDIA's `ga102` loaders and `sm_86` kernels, a Blackwell card that it boots through FSP and runs `sm_120` kernels. Of the RTX 40 series only the 4090 has run. Tested against simulated configuration space shaped like an RTX 4090 the dock held; not on hardware.
- **`--smoke` alone prints one telemetry line** after the workload and clears nothing.
- **`--telemetry` on a cold card boots it**, because it opens a `MemoryContext`. It needs the firmware cache but not the compiler.
- **If the card cannot be opened**, the doctor falls back to reading the dock alone (USB speed, bridge link state, slot state) and reports why the open failed. This fallback, the plain run's `pcie_slot` check, and the empty-slot findings above have only been tested against simulated configuration space, not against a dock with its card removed.
- **In a program**, `context.read_telemetry()` returns the same snapshot, `assess_telemetry(snapshot)` the same findings, and `snapshot.summary()` the one-line form. `context.pci_link_health` is now the slot link; the GPU function's own link, which always reads Gen5 x16, moved to `context.pci_endpoint_link_health`. Units, cost and limits are in [Telemetry](compatibility.md#telemetry).

## Watching a running job: `chestnut-smi`

`chestnut-smi` prints what `nvidia-smi` prints, in the same 91-column frame, with the same flags and query field names, so people and agents can read it without learning anything new. With an RTX 4090 in the dock it shows the card's telemetry: on a terminal the table at once, a status line on standard error while the card's firmware starts (about 7 s, up to 30 s), then the readings (a file or a pipe gets only the readings), and the card is reset when it exits. With the AMD card it works whether the device is free or a job is using it:

```text
+-----------------------------------------------------------------------------------------+
| CHESTNUT-SMI 0.1.0.dev0           Driver Version: 0.1.0.dev0     Dock: 8516b768-CLEAN   |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  AMD Radeon RX 9060             N/A |   00000000:04:00.0 N/A |                  N/A |
|  0%   45C    N/A            36W /  132W |     256MiB /   8144MiB |     54%   E. Process |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A           90146      C   python train.py                         256MiB |
+-----------------------------------------------------------------------------------------+

+-----------------------------------------------------------------------------------------+
| Dock:                                                                                   |
|  USB SuperSpeedPlus 10/20 Gbps    Slot Gen3 x2 of Gen3 x4    Link errors: none          |
|  Source: process 90146, 0.0 s ago                                                       |
+-----------------------------------------------------------------------------------------+
```

- **Flags, as in `nvidia-smi`:** no arguments (the table), `-L`, `-i 0`, `-l [SEC]` (every 5 seconds when `SEC` is left out), `-lms MS`, `-f FILE`, `--query-gpu=...`, `--query-compute-apps=...`, `--format=csv[,noheader][,nounits]` (a query without it prints CSV with a header), `--help-query-gpu`, `--help-query-compute-apps`, `--version`. A loop starts its readings one interval apart, however long each takes. One addition: `--timeout SEC` (default 2), how long to wait for a busy owner to answer. `-q` and `-x` are refused with an explicit message and exit status 2.
- **Fields.** Every `nvidia-smi` 580 `--query-gpu` name is accepted. The ones this device can fill carry real readings (`name`, `pci.bus_id`, `temperature.gpu`, `power.draw`, `power.limit`, `memory.total`, `memory.used`, `memory.free`, `utilization.gpu`, `utilization.memory`, `clocks.current.graphics`, `clocks.current.memory`, `fan.speed`, `pcie.link.gen.current`, `pcie.link.width.current`, and more); the rest print `N/A`, as `nvidia-smi` does for a field a card does not support. `serial` and `uuid` are always `N/A`. `pstate` is filled for the RTX 4090 only. Our own fields: `temperature.gpu.hotspot`, `fan.rpm`, `usb.speed`, `dock.firmware`, `slot.state`, `snapshot.pid`, `snapshot.age`.
- **What the columns mean here.** `Temp` is the edge sensor; the hotspot is a query field. `Memory-Usage` is everything the owning process has mapped (allocated plus cached). `Compute M.` is always `E. Process`, because one process owns the device. The link fields describe the slot link, the one that limits throughput, not the card's own Gen5 x16 link.
- **The `Dock:` box is ours.** USB speed, the slot link against what it could train at, link errors, each finding as a `Note:`, `Warning:` or `Error:` line, and a `Source:` line saying whether the reading was taken directly or by which process, and how long ago.
- **Exit status.** 0 with a fresh reading; 2 for a usage error (`Field "x" is not a valid field to query.`, `Format modifier is not recognized.`, a loop interval of 0); 6 with `No devices were found` when no dock is attached or `-i` is not 0; 255 for an option that does not exist. Those messages go to standard output, as `nvidia-smi`'s do. 9 is ours, with the reason on standard error: a dock is attached but could not be opened, read and closed cleanly (this includes a dock with no card that answers), or its owner gave no fresh reading. What the readings say never changes the exit status: a reading with a link-error finding is printed, with the finding in the `Dock:` box, and exits 0. Use `chestnut-doctor --telemetry` for a pass/warn/fail verdict.
- **If the owner does not answer in time** (it is inside one long GPU wait, or it was started with a version that has no telemetry thread), the exit status is 9 and a `--query-gpu` prints no row, so a script never takes an old or missing reading for a current one. The table is still printed for a person: it shows the last reading it gave, with `Source: process N, 42.0 s ago; it did not answer this request`, or, if it never gave one, `N/A` readings and `Process N holds the device and did not answer; there is no reading to show`.
- **If the owner is capturing a graph**, it answers that it cannot read right now; the table says so and the exit status is 9. Reading telemetry during capture would invalidate the capture, so it is never done on a viewer's behalf.
- **A forked child does not answer.** The thread belongs to the process that called `MemoryContext.open()`.
- **The process name is the owner's command line**, on one line, and in CSV without commas, so that it cannot split a row. `nvidia-smi` prints the executable's path there.

## The RTX 4090 was not reset, or the link is down after `chestnut-smi`

`chestnut-smi` resets the RTX 4090 when it exits, and a Ctrl-C does not stop that: a reset it interrupts is started again, and it ends with `Putting the card back was interrupted: ... the card at 0000:02:00.0 was reset` (exit status 9). Nothing more needs doing then. If instead it says the card `was not reset` and to power-cycle the dock (three Ctrl-C each stopped the reset, the dock answered nothing, or a read of the dock's memory was left armed), switch the dock's power off and on before running anything else: the card may still be running its firmware, or the bridge above it may still hold its bus in reset, and then the next run stops at `PCIe link not up ... check that a card is seated`, which a card that is seated does not fix. A tool does not finish such a half-done reset by itself. This applies to the NVIDIA card only; the AMD card's recovery is unchanged (see above).

## The RTX 4090 is refused with "a loader has already run on the card ... reset it first"

An open of the RTX 4090 finds a card that is still booted from an earlier process and refuses it: `NvCardNeedsResetError: NVIDIA boot, card setup: a loader has already run on the card (WPR2 0x...): reset it first`, with the note `this open reset the card as it let it go: open it again, and it boots`. A process that opened the card and ended without putting it back leaves it so: one that left before its exit functions ran, or, before the close at interpreter exit was added, one that simply exited without closing. The boot only reads the card before refusing it, and the refused open then resets the card through its bridge and frees the lock clean on its way out. **Through PyTorch** (`open_card_context`, so `chestnut_py`'s first use and `init`, through `NvMemoryContext.open`) you do not see the refusal: the open warns (`RuntimeWarning: the NVIDIA GeForce RTX 4090 was left booted by an earlier process that did not close it: the refused open reset it, and it is being opened again`) and opens the card once more, at the cost of one more boot; only when that refusal's own reset and lock release succeeded, and only once, so a second refusal, a failed reset or any other error is raised as it is. This ran on the card on 2026-12-20, commit `6b849d0`, by a throwaway script rather than a test in the repository: after a process left through `os._exit(0)`, `open_card_context()` warned exactly once, returned its context after 23.6 s and computed correctly, and the card was reset after; it was not run with warnings made errors (`-W error`). **A direct `NvContext.open`** refuses once, with the note: **open it again**, and the next open boots the card. Seen on the card on 2026-12-20 for a process that left through `os._exit(0)`, again on `6b849d0`; a process killed by a signal (`kill -9`) or a crash of the interpreter is expected to leave the same state, but was not run. `chestnut-smi` works too: its boot finds the card booted, resets it and boots it again (`nv_boot.boot_nv_gsp`: a card that needs a reset is reset and tried once more), then resets it again when it exits. If `chestnut-smi` itself reports that the card `was not reset`, see the section above.

## An RTX 4090 open fails while the card boots

A failed compute boot (`NvContext.open`, so PyTorch's open too) resets the card and releases the lock before the error is raised, so the next open boots it: open it again. Keep the full error text, notes included, before anything else: it is what says where the boot stopped. Seen once on the card, on 2026-12-20, commit `6b849d0`: an open failed after the firmware image had been streamed (its last note: right after the image stream SEC2's mailbox read `0x00212000` and its processor control `0x00000000`), and the next open booted. That error text was not kept, so the cause is not known.

## Reading the onboard Chestnut FT230X debug UART & software bridge reset

Chestnut exposes a dedicated onboard **FTDI FT230X** (`0x0403:0x6015`) USB-to-UART debug port alongside the primary `0x3801:0x0001` USB 3 data port. On macOS it enumerates as `/dev/cu.usbserial-*` (for example `/dev/cu.usbserial-XXXXXXXX`). The `asm2464pd-firmware` (`8516b768`) initializes its 8051 debug console (`uart_init()`) at **921600 baud, 8N1, no flow control**.

Run `uv run chestnut-doctor --uart` (or call `chestnut_pci.debug_uart.read_debug_uart_snapshot()`) to open `/dev/cu.usbserial-*` read-only and non-blocking (`O_RDONLY | O_NONBLOCK | O_NOCTTY`, configured to `921,600` baud via Darwin `IOSSIOSPEED` and flushing stale `9600`-baud `AppleUSBFTDI` idle bytes without touching `CBUS1`/`CBUS2` straps), even while another process owns the GPU. When `ASM2464PD` itself needs a reset, `uv run chestnut-doctor --reset-bridge` (or `chestnut_pci.debug_uart.reset_chestnut_bridge()` / `chestnut_runtime.recover_device(reset_bridge=True)`) verifies FT230X EEPROM `CBUS1=GPIO` and `CBUS2=GPIO` over `libusb` `EP0` without detaching `AppleUSBFTDI`, pulses `CBUS2` (`CBUS_RESET` while holding `CBUS1=0`), waits for `0x3801:0x0001` re-enumeration, and recovers or cold-boots the GPU.

## Information to include in a report

Record the exact command and full output (`chestnut-doctor --json`), macOS version, Apple Silicon model, Python/PyTorch/torchvision versions, COMGR/libusb details, Chestnut `asm2464pd-firmware` product string (`ioreg -p IOUSB -w 0`), and whether any other GPU runtime was active. Include a minimal deterministic reproduction and the [compatibility matrix](compatibility.md) entry involved. Hardware evidence must come from a serial on-device run, not a fake backend.

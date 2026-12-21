# chestnut-runtime

Zero-PyTorch bare-metal AMD RDNA4 (`gfx1200`) compute runtime for [Chestnut](https://comma.ai/shop/chestnut) eGPUs on macOS, built on `chestnut-pci`.

Provides firmware boot, four-level `VMID0` page tables, TLSF device allocation, AMD COMGR compilation and Wave32 ISA static linting, PM4 persistent submission streams, `StreamGraph` capture/replay, pre-compiled custom kernel launches, and link/power/temperature telemetry with actionable findings (`MemoryContext.read_telemetry()`, `assess_telemetry`, `chestnut-doctor --telemetry`) without PyTorch or TinyGrad dependencies.

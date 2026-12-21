# chestnut-pci

Zero-dependency user-space USB 3 / ASM2464PD bridge transport, PCIe configuration, resizable-BAR setup, bounds-checked BAR MMIO access, and card-free dock telemetry (USB speed, slot state, per-hop link health, AER link-error flags) for [Chestnut](https://comma.ai/shop/chestnut) eGPUs on macOS.

Requires Python `3.11`–`3.13` and `libusb-1.0` (`brew install libusb`), with zero third-party Python dependencies.

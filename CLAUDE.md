# Claude Code / Agent Instructions

Read and follow [AGENTS.md](AGENTS.md) (mandatory contributor guardrails, required checks, and serial hardware test rules) and [AGENT.md](AGENT.md) (code map, architecture invariants, submission stream rules, crash recovery, and TinyGrad oracle boundaries) before making any changes in this repository.

Hardware note: Chestnut has two separate USB-C ports: the primary USB 3 data port (`0x3801:0x0001`, required) and a separate side FT230X debug UART/reset port (`0x0403:0x6015` / `/dev/cu.usbserial-*`, optional). Some users will have the side debug port plugged in (enabling `chestnut-doctor --uart` and `--reset-bridge`) and some will not; never assume the side debug cable is attached for normal runtime operation, Level-1 crash self-healing (`chestnut-doctor --recover`), or baseline hardware tests.

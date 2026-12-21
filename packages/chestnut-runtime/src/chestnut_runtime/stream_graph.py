from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from chestnut_runtime.amd_vector import _LOCAL_THREADS

if TYPE_CHECKING:
    from chestnut_runtime.amd_compiler import AmdKernelImage


class StreamGraphState(StrEnum):
    CAPTURING = "capturing"
    READY = "ready"
    INVALID = "invalid"
    RESET = "reset"


@dataclass(frozen=True, slots=True)
class RecordedLaunch:
    kernel: "AmdKernelImage"
    kernargs: bytes
    global_threads: int
    label: str
    kernel_name: str
    sizes: tuple[int, ...]
    local_threads: int = _LOCAL_THREADS
    global_size: tuple[int, int, int] | None = None
    local_size: tuple[int, int, int] | None = None

    @property
    def effective_global_size(self) -> tuple[int, int, int]:
        return (self.global_threads, 1, 1) if self.global_size is None else self.global_size

    @property
    def effective_local_size(self) -> tuple[int, int, int]:
        return (self.local_threads, 1, 1) if self.local_size is None else self.local_size


@dataclass(slots=True, eq=False)
class StreamGraph:
    graph_id: int
    state: StreamGraphState = StreamGraphState.CAPTURING
    launches: list[RecordedLaunch] = field(default_factory=list)
    invalid_reason: str | None = None
    command_words: tuple[int, ...] = ()
    command_virtual: int = 0
    image_bytes: int = 0
    kernarg_bytes: int = 0
    owned: list[int] = field(default_factory=list)
    allocated: set[int] = field(default_factory=set)
    referenced: set[int] = field(default_factory=set)
    held: list[int] = field(default_factory=list)
    frees_during_capture: int = 0
    error_word_virtual: int | None = None
    error_word_owner: object | None = None
    debug: bool = False
    kernarg_virtual: int = 0
    kernarg_offsets: tuple[int, ...] = ()
    # How long the last replay took, so the next wait can stay off the bus until it is due.
    replay_seconds: float | None = None

    @property
    def command_dwords(self) -> int:
        return len(self.command_words)

    def touches(self, virtual_address: int) -> bool:
        return virtual_address in self.allocated or virtual_address in self.referenced

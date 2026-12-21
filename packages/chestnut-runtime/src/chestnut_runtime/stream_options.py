import os
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

_PREFIX = "CHESTNUT_STREAM_"
_MAX_BATCH_DISPATCHES = 4096


@dataclass(frozen=True, slots=True)
class StreamOptions:
    """Select the submission mechanisms a memory context uses."""

    in_stream_visibility: bool = False
    host_flush_requires_idle: bool = True
    async_submit: bool = False
    async_free: bool = False
    async_rng: bool = False
    batch_dispatches: int = 1
    sdma_transfers: bool = False
    synchronous: bool = False
    verify: bool = False
    trace: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.batch_dispatches <= _MAX_BATCH_DISPATCHES:
            msg = (
                f"StreamOptions.batch_dispatches must be in 1..{_MAX_BATCH_DISPATCHES}, "
                f"got {self.batch_dispatches}"
            )
            raise ValueError(msg)
        if self.batch_dispatches > 1 and not self.async_submit:
            msg = "StreamOptions.batch_dispatches > 1 requires async_submit"
            raise ValueError(msg)
        if self.batch_dispatches > 1 and not self.async_free:
            # A synchronous free waits for the stream, which flushes the open batch; a free
            # triggered by garbage collection mid-batch would re-enter it half-built.
            msg = "StreamOptions.batch_dispatches > 1 requires async_free"
            raise ValueError(msg)
        if self.async_free and not self.async_submit:
            msg = "StreamOptions.async_free requires async_submit"
            raise ValueError(msg)
        if self.async_rng and not self.async_submit:
            msg = "StreamOptions.async_rng requires async_submit"
            raise ValueError(msg)
        if self.verify and self.synchronous:
            msg = "StreamOptions.verify and synchronous are mutually exclusive"
            raise ValueError(msg)

    @classmethod
    def from_environment(cls, environ: "Mapping[str, str]" = os.environ) -> "StreamOptions":
        names = {item.name.upper(): item for item in fields(cls)}
        values: dict[str, bool | int] = {}
        for key, raw in environ.items():
            if not key.startswith(_PREFIX):
                continue
            item = names.get(key.removeprefix(_PREFIX))
            if item is None:
                msg = f"Unknown stream option {key}; expected one of {sorted(names)}"
                raise ValueError(msg)
            if item.name == "batch_dispatches":
                values[item.name] = int(raw)
            elif raw in {"0", "1"}:
                values[item.name] = raw == "1"
            else:
                msg = f"{key} must be 0 or 1, got {raw!r}"
                raise ValueError(msg)
        if values.get("async_submit") is False:
            # Turning off async submission also turns off what depends on it, unless asked.
            values.setdefault("async_free", False)
            values.setdefault("async_rng", False)
        if values.get("async_free") is False:
            values.setdefault("batch_dispatches", 1)
        return replace(DEFAULT_STREAM_OPTIONS, **values)

    def effective(self) -> "StreamOptions":
        if not self.synchronous:
            return self
        return replace(
            self,
            in_stream_visibility=False,
            host_flush_requires_idle=True,
            async_submit=False,
            async_free=False,
            async_rng=False,
            batch_dispatches=1,
            sdma_transfers=False,
        )


# Proven on RX 9060 (gfx1200) across the full serial hardware suite:
# - stream visibility/batching: artifacts/v0.1/stream-batched-full.log
# - SDMA0 + ASM24 0xF2 bulk DMA: artifacts/v0.2/sdma-stream-gate-full.log
DEFAULT_STREAM_OPTIONS = StreamOptions(
    in_stream_visibility=True,
    host_flush_requires_idle=False,
    async_submit=True,
    async_free=True,
    async_rng=True,
    batch_dispatches=64,
    sdma_transfers=True,
)

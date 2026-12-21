"""PyTorch's context for whichever card is in the dock: the AMD card's or the RTX 4090's.

``open_card_context`` takes no argument that picks a vendor; the card in the dock does. It opens
``MemoryContext`` exactly as PyTorch always has. That open routes the dock to the card and refuses
any card that is not AMD's before anything is written to it, putting the bridges back as it found
them and letting the dock and the lock go (``supported_card.refuse_unsupported_card``); for an AMD
card it is the open itself, unchanged. When the refused card is the RTX 4090
(``supported_card.is_telemetry_card``), ``NvMemoryContext.open`` then takes the lock and the dock
again and boots it. So the RTX 4090 costs one more opening and closing of the dock before its own
(the lock, the USB session, the walk to the card and the walk back), the refusal ``chestnut-smi``
already makes on that card every time it starts. Any other card's refusal is raised as it is.

``nv_memory_context``, and through it TinyGrad's copy, is imported only on the RTX 4090's
branch, so importing this module, or ``chestnut_runtime``, loads no NVIDIA compute module.
"""

from typing import TYPE_CHECKING

from chestnut_runtime.memory_context import MemoryContext
from chestnut_runtime.supported_card import UnsupportedCardError, is_telemetry_card

if TYPE_CHECKING:
    from chestnut_runtime.nv_memory_context import NvMemoryContext
    from chestnut_runtime.stream_options import StreamOptions


def open_card_context(
    *,
    timeout: float = 1.0,
    high_performance: bool = True,
    stream_options: "StreamOptions | None" = None,
) -> "MemoryContext | NvMemoryContext":
    """Open the first dock's card's context: the AMD card's, or the RTX 4090's.

    ``MemoryContext`` for the AMD card, ``NvMemoryContext`` for the RTX 4090; any other card is
    refused untouched with ``MemoryContext.open``'s own error.

    ``timeout`` is how long a launch waits for its completion, on either card, 1 s unless given
    (``NvContext`` alone defaults to 30 s). On the RTX 4090 a launch that takes longer, even a
    healthy one, leaves the context refusing every call until it is closed; the card works again
    only after that reset and a fresh boot, about 23 s.
    ``high_performance`` pins the AMD card's clocks; the RTX 4090 has no such setting, so it
    is not passed there. ``stream_options`` are the AMD card's submission-stream settings and
    are passed only when given; on the RTX 4090 they mean nothing, so giving them raises
    ``ValueError`` before that card is opened.
    """
    try:
        if stream_options is None:
            return MemoryContext.open(timeout=timeout, high_performance=high_performance)
        return MemoryContext.open(
            timeout=timeout, high_performance=high_performance, stream_options=stream_options
        )
    except UnsupportedCardError as refusal:
        if not is_telemetry_card(refusal.identity):
            raise
    # The RTX 4090, refused by the AMD open untouched; opened here, outside the handler, so its
    # own errors are not chained to that refusal.
    if stream_options is not None:
        msg = (
            "stream_options are the AMD card's submission-stream settings and mean nothing on "
            "the NVIDIA card in the dock; open it without them"
        )
        raise ValueError(msg)
    from chestnut_runtime.nv_memory_context import (  # noqa: PLC0415 - NVIDIA only, see above
        NvMemoryContext,
    )

    return NvMemoryContext.open(timeout=timeout)


__all__ = ["open_card_context"]

"""Requests to the firmware once the card is booted: telemetry, its own client, its messages.

``boot_nv_tinygrad`` (``nv_tg_boot``) leaves the firmware at "init done" with ``status_messages``
installed as the reader of its status queue. From there ``start_telemetry`` makes the root client,
device and subdevice and has the firmware publish its readings in the dock (``read_telemetry``);
``make_golden_image`` sets up the firmware's own client as TinyGrad's ``init_hw`` goes on to; and
``drain_status_queue`` reads whatever the firmware has sent, between transfer rounds.
"""

import ctypes
import itertools
from collections.abc import Callable, Iterator
from typing import Any, Final

from chestnut_pci.errors import ChestnutError
from chestnut_runtime.nv_card import NvBootStage, NvGspRequestError
from chestnut_runtime.nv_dock_layout import DOCK_BYTES, PAGE, QUEUE_BYTES, TELEMETRY_PAGE, dock_bus
from chestnut_runtime.nv_gsp_rpc import (
    PRIV_ROOT_CLIENT,
    GspFunction,
    GspMessage,
    GspMessageError,
    TelemetryRequests,
    check_result,
    read_status_queue,
    telemetry_requests,
)
from chestnut_runtime.nv_gsp_structs import QueueTxHeader
from chestnut_runtime.nv_telemetry_page import NvSharedReadings, decode_shared_data
from chestnut_runtime.nv_tg_card import NvTgCard
from chestnut_runtime.nv_tinygrad import load

_ip = load("tinygrad.runtime.support.nv.ip")
_gpu = load("tinygrad.runtime.autogen.nv_570")

_WRITE_PTR_WORD: Final = 4  # msgqTxHeader.writePtr, in dwords
_STATUS_ENTRIES: Final = QueueTxHeader.for_queue(QUEUE_BYTES).msg_count
_FAULTS: Final = frozenset({GspFunction.OS_ERROR_LOG, GspFunction.MMU_FAULT_QUEUED})
_ERROR_LOG_TEXT_AT: Final = 12  # where an OS_ERROR_LOG message's text starts, as TinyGrad reads it
TELEMETRY_PERIOD_MS: Final = 1000
_RESERVED_VA_BYTES: Final = 512 << 20  # TinyGrad's page tables reserved for the firmware
BIG_PAGE: Final = 2 << 20  # TinyGrad's memory manager maps 2 MB pages where aligned to them


def round_up(value: int, multiple: int) -> int:
    """``value`` up to a whole number of ``multiple`` (TinyGrad's ``round_up``, typed)."""
    return -(-value // multiple) * multiple


def start_telemetry(card: NvTgCard) -> TelemetryRequests:
    """Make the root client, device and subdevice, and have the firmware publish its readings.

    The firmware then writes them into the dock's telemetry page every second
    (``nv_telemetry_page.decode_shared_data`` reads the page). The requests are the native
    boot's, sent through TinyGrad's queue; TinyGrad's own next handles then follow them.
    Returns the requests, which name the device and subdevice made.
    """
    gsp = card.nvdev.gsp
    requests = telemetry_requests(dock_bus(TELEMETRY_PAGE), poll_period_ms=TELEMETRY_PERIOD_MS)
    for function, payload in requests.payloads:
        gsp.cmd_q.send_rpc(function, payload)
        gsp.stat_q.wait_resp(function)
    gsp.priv_root, gsp.subdevice = PRIV_ROOT_CLIENT, requests.subdevice
    gsp.handle_gen = itertools.count(requests.subdevice + 1)
    return requests


def read_telemetry(card: NvTgCard) -> NvSharedReadings:
    """Read the telemetry page ``start_telemetry`` set up, from the dock."""
    return decode_shared_data(card.read_dock(DOCK_BYTES)[TELEMETRY_PAGE : TELEMETRY_PAGE + PAGE])


def make_golden_image(card: NvTgCard, objects: TelemetryRequests) -> None:
    """Set up the firmware's own client, as TinyGrad's ``init_hw`` goes on after "init done".

    Its ``init_golden_image``: the client's address space and reserved page tables, a channel,
    and the engine context promoted, with a compute and a copy object. Call it once, after
    ``start_telemetry``, whose device and subdevice it uses.
    """
    device, subdevice = objects.device, objects.subdevice
    gsp, mm, pages = card.nvdev.gsp, card.nvdev.mm, _RESERVED_VA_BYTES
    # TinyGrad's NV_GSP.init_hw, right after "init done": the window back to physical
    # addresses. The dock's boot stops before it; every run on the card did it here.
    card.nvdev.NV_PBUS_BAR1_BLOCK.write(mode=0, target=0, ptr=0)
    vaspace = gsp.rpc_rm_alloc(
        device, _gpu.FERMI_VASPACE_A, _gpu.NV_VASPACE_ALLOCATION_PARAMETERS()
    )
    table = _gpu.NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_PARAMS()
    info = gsp.rpc_rm_control(subdevice, _gpu.NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE, table)
    gsp.runlists = {e.engineData[2]: e.engineData[3] for e in info.entries[: info.numEntries]}
    low = mm.alloc_vaddr(pages)
    pdes = _gpu.struct_NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS(
        pageSize=pages, numLevelsToCopy=3, virtAddrLo=low, virtAddrHi=low + pages - 1
    )
    for level, pt in enumerate(mm.page_tables(low, size=pages)):
        pdes.levels[level] = _gpu.struct_NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS_level(
            physAddress=pt.paddr,
            size=mm.pte_cnt[0] * 8 if level == 0 else PAGE,
            pageShift=mm.pte_covers[level].bit_length() - 1,
            aperture=1,
        )
    gsp.rpc_rm_control(vaspace, _gpu.NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES, pdes)

    ring = mm.valloc(PAGE, contiguous=True)  # 5c: the firmware client's channel
    control = ring.paddrs[0][0] + 0x20 * 8
    params = _gpu.NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS(
        gpFifoOffset=ring.va_addr,
        gpFifoEntries=32,
        engineType=0x1,
        cid=3,
        hVASpace=vaspace,
        userdOffset=(ctypes.c_uint64 * 8)(0x20 * 8),
        userdMem=_gpu.NV_MEMORY_DESC_PARAMS(base=control, size=0x20, addressSpace=2),
        internalFlags=0x1A,
        flags=0x200320,
    )
    channel = gsp.rpc_rm_alloc(device, gsp.gpfifo_class, params)

    buffers = _gpu.NV2080_CTRL_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO_PARAMS()
    command = _gpu.NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO
    engine = gsp.rpc_rm_control(subdevice, command, buffers).engineContextBuffersInfo[0].engine

    def size(index: int, align: int | None = None, add: int = 0) -> int:
        return round_up(int(engine[index].size) + add, align or int(engine[index].alignment))

    graphics = _gpu.NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS
    patch = size(_gpu.NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS_PATCH)
    # TinyGrad's buffers 3 to 10 are the engine's entries 17 to 24; 5 is aligned to 2 MB.
    configs = {x: size(x + 14, BIG_PAGE if x == 5 else None) for x in range(3, 11)}  # noqa: PLR2004
    desc = _ip.GRBufDesc
    gsp.grctx_bufs = {  # 5d: the engine context ("golden image"), as TinyGrad sizes it
        0: desc(size(graphics, add=0x40000), phys=True, virt=True),
        1: desc(patch, phys=True, virt=True, local=True),
        2: desc(patch, phys=True, virt=True),
        **{x: desc(configs[x], phys=False, virt=True) for x in range(3, 7)},
        9: desc(configs[9], phys=True, virt=True),
        10: desc(configs[10], phys=True, virt=False),
        11: desc(configs[10], phys=True, virt=True),  # TinyGrad's: 11 takes 10's size
    }
    shared = {k: v for k, v in gsp.grctx_bufs.items() if not v.local}
    gsp.promote_ctx(gsp.priv_root, subdevice, channel, shared)
    gsp.rpc_rm_alloc(channel, gsp.compute_class, None)
    gsp.rpc_rm_alloc(channel, gsp.dma_class, None)


def _refuse_errors(message: GspMessage) -> None:
    stage = NvBootStage.REQUEST
    if message.function == GspFunction.OS_ERROR_LOG:
        text = message.payload[_ERROR_LOG_TEXT_AT:].rstrip(b"\x00").decode(errors="replace")
        msg = f"the firmware logged an error: {text}"
        raise NvGspRequestError(stage, msg)
    if message.function == GspFunction.MMU_FAULT_QUEUED:
        msg = "the firmware reported an MMU fault (MMU_FAULT_QUEUED)"
        raise NvGspRequestError(stage, msg)
    try:
        check_result(message)
    except GspMessageError as error:
        raise NvGspRequestError(stage, str(error)) from error


def status_messages(
    gsp: Any,  # noqa: ANN401 - TinyGrad's NV_GSP
    read_dock: Callable[[int], bytes],
) -> Iterator[tuple[int, bytes]]:
    """Every message the firmware wrote since the last read, from one read of the dock.

    It replaces TinyGrad's reader once the card is booted. That one reads the dock twice per
    message and does not follow a message past the end of the ring, which in the dock has 17
    entries, not TinyGrad's 63. Each message's entries are handed back first (TinyGrad runs the
    CPU sequencer first; the card booted with this order), then the CPU sequencer is run, and an
    error log, an MMU fault or a failed request raises. An error log or an MMU fault also sets
    TinyGrad's sticky ``nvdev.is_err_state``, as TinyGrad's reader does, wherever the queue is
    read (a wait, a drain between transfer rounds, a firmware request); from then on
    ``NvCompute`` refuses every call until the card is reset. TinyGrad raises only at its next
    wait for work; here the read itself raises too, with the log's text.
    """
    queue = gsp.stat_q
    read = int(queue.rx_view[0])
    if read == int(queue.tx_view[_WRITE_PTR_WORD]):
        return
    snapshot = read_dock(QUEUE_BYTES)
    try:
        messages = read_status_queue(snapshot, read).messages
    except ChestnutError as error:  # a malformed queue or message
        raise NvGspRequestError(NvBootStage.REQUEST, str(error)) from error
    for message in messages:
        read = (read + message.elements) % _STATUS_ENTRIES
        queue.rx_view[0] = read
        if message.function == GspFunction.GSP_RUN_CPU_SEQUENCER:
            gsp.run_cpu_seq(message.payload)
        if message.function in _FAULTS:  # sticky, as TinyGrad's: compute refuses until a reset
            gsp.nvdev.is_err_state = True
        _refuse_errors(message)
        yield message.function, message.payload


def drain_status_queue(card: NvTgCard) -> int:
    """Read every message the firmware has waiting; return how many. Raises on a reported error.

    Call it between transfer rounds, never while dock slots are armed (design, "My calls" 9).
    """
    return sum(1 for _ in status_messages(card.nvdev.gsp, card.read_dock))

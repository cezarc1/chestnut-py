import pytest

from chestnut_runtime import AmdElementwiseDType, gemv_kernel
from tests.unit.pytorch.test_generic_ops import _run
from tests.unit.pytorch.test_graph_api import _GRAPH_FAKE

# The fake context records every custom launch and, while the graph fake captures, keeps the
# captured ones apart; replays only append to ``calls``. Tensors live in the fake's memory.
_ENGINE = (
    _GRAPH_FAKE
    + """
import importlib.util
from pathlib import Path


def load(name):
    path = Path("examples/qwen3_asr") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_qwen3_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference, kernels, engine_module = load("reference"), load("decode_kernels"), load("engine")
config = reference.DecoderConfig(
    layers=2, hidden=64, intermediate=128, heads=4, kv_heads=2, head_dim=16, vocab=97, slots=32
)
decoder = reference.ReferenceDecoder(config).to(torch.bfloat16)
reference.randomize_(decoder, 1)
decoder = decoder.to(D).requires_grad_(False)
weights = engine_module.DecoderWeights.from_reference(decoder)
MAX_NEW = 8
END = (5, 96)
engine = engine_module.DecodeEngine(weights, config, MAX_NEW, END)
CACHE = (config.kv_heads, config.head_dim)


def replays():
    return sum(call[0] == "replay" for call in calls)


# A host model of what a replayed step does to the state and the outputs: each live stream
# (done flag clear, count below max_new) takes the next token of its script, as finish does.
# Each replay runs it on the engine named ``stepped``; the host's reads during decode are
# logged in ``calls`` as ("read", bytes), the model's own are not.
SCRIPTS = {}
stepped = None
_modelling = [False]
_read_va = context.read_va


def read_va(va, nbytes):
    if not _modelling[0]:
        calls.append(("read", nbytes))
    return _read_va(va, nbytes)


context.read_va = read_va


def device_step(graph):
    calls.append(("replay", graph.graph_id))
    if stepped is None:
        return
    _modelling[0] = True
    b = stepped.buffers
    state, out = b.state.cpu(), b.out.cpu()
    for s in range(state.shape[0]):
        token, position, count, done = state[s].tolist()
        if done or count >= out.shape[1]:
            continue
        picked = SCRIPTS[s][count]
        out[s, count] = picked
        state[s] = torch.tensor([picked, position + 1, count + 1, int(picked in END)])
    b.state.copy_(state)
    b.out.copy_(out)
    _modelling[0] = False


context.graph_replay = device_step


def reads():
    return [call[1] for call in calls if call[0] == "read"]


def caches(length, generator=None):
    def one():
        return torch.randn((length, *CACHE), generator=generator).to(torch.bfloat16)
    return [one() for _ in range(config.layers)], [one() for _ in range(config.layers)]
"""
)


@pytest.fixture(autouse=True)
def _compiler() -> None:
    # The engine compiles the kernels; skip only when this host cannot compile at all.
    try:
        gemv_kernel(AmdElementwiseDType.BF16)
    except Exception as error:  # noqa: BLE001 - any loader or device-library failure skips
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")


def test_the_captured_step_is_every_launch_in_order_on_the_right_buffers() -> None:
    _run(
        _ENGINE
        + """
import struct

launches = context.captured_custom_launches
assert len(launches) == 7 * config.layers + 4 == 18
assert tuple(launches) == engine.launches
assert [call[0] for call in calls] == ["empty_cache", "begin", "end"], calls
layer = ["attn_norm", "attn_in", "attend", "attn_out", "mlp_norm", "mlp_in", "mlp_out"]
names = [s.kernel_name for s in launches]
assert names == ["embed", *layer * config.layers, "final_norm", "head", "finish"]

b = engine.buffers


def span(tensor):
    return (tensor.data_ptr(), tensor.numel() * tensor.element_size())


def w(name):
    # The decoder's own parameter: a weight the engine copied would have another address.
    return span(decoder.get_parameter(f"{name}.weight"))


assert (b.state.dtype, tuple(b.state.shape)) == (torch.int32, (1, kernels.STATE_SIZE))
assert (b.all_done.dtype, tuple(b.all_done.shape)) == (torch.int32, (1,))
assert (b.out.dtype, tuple(b.out.shape)) == (torch.int32, (1, MAX_NEW))
# The operands of the multiplies are BF16; the residual stream and the sums are FP32.
assert [t.dtype for t in (b.h, b.o, b.act)] == [torch.bfloat16] * 3
assert [t.dtype for t in (b.x, b.qkv, b.logits)] == [torch.float32] * 3
# The end tokens are on the device from construction, padded with zeros past their count.
assert b.end_tokens.dtype == torch.int32
assert b.end_tokens.cpu().tolist() == [5, 96, 0, 0, 0, 0, 0, 0]
for c in b.keys + b.values:
    assert c.dtype == torch.bfloat16 and tuple(c.shape) == (1, 32, *CACHE)
assert len(b.keys) == len(b.values) == config.layers
cos, sin = reference.rope_tables(config, config.slots, torch.float32, "cpu")
assert torch.equal(b.cos.cpu(), cos) and torch.equal(b.sin.cpu(), sin)

embed = launches[0]
state, done = span(b.state), span(b.all_done)
assert embed.read_spans == (state, w("embed_tokens"))
assert embed.write_spans == (done, span(b.x))
for i in range(config.layers):
    layer_launches = launches[1 + 7 * i : 8 + 7 * i]
    attn_norm, attn_in, attend, attn_out, mlp_norm, mlp_in, mlp_out = layer_launches
    p = f"layers.{i}."
    assert attn_norm.read_spans == (span(b.x), w(p + "input_layernorm"), state)
    assert attn_norm.write_spans == (span(b.h),)
    attention = (w(p + "self_attn.q_proj"), w(p + "self_attn.k_proj"), w(p + "self_attn.v_proj"))
    assert attn_in.read_spans == (span(b.h), *attention, state, done)
    assert attn_in.write_spans == (span(b.qkv),)
    assert attend.read_spans == (
        span(b.qkv),
        w(p + "self_attn.q_norm"),
        w(p + "self_attn.k_norm"),
        span(b.cos),
        span(b.sin),
        state,
        span(b.keys[i]),
        span(b.values[i]),
    )
    assert attend.write_spans == (span(b.keys[i]), span(b.values[i]), span(b.o))
    assert attn_out.read_spans == (span(b.o), w(p + "self_attn.o_proj"), span(b.x), state, done)
    assert attn_out.write_spans == (span(b.x),)
    assert mlp_norm.read_spans == (span(b.x), w(p + "post_attention_layernorm"), state)
    assert mlp_norm.write_spans == (span(b.h),)
    mlp = (w(p + "mlp.gate_proj"), w(p + "mlp.up_proj"))
    assert mlp_in.read_spans == (span(b.h), *mlp, state, done)
    assert mlp_in.write_spans == (span(b.act),)
    assert mlp_out.read_spans == (span(b.act), w(p + "mlp.down_proj"), span(b.x), state, done)
    assert mlp_out.write_spans == (span(b.x),)
final_norm, head, finish = launches[-3:]
assert final_norm.read_spans == (span(b.x), w("norm"), state)
assert final_norm.write_spans == (span(b.h),)
assert head.read_spans == (span(b.h), w("embed_tokens"), state, done)
assert head.write_spans == (span(b.logits),)
assert finish.read_spans == (span(b.logits), state, span(b.end_tokens))
# finish's arguments end with the vocabulary, max_new and the number of end tokens.
assert finish.kernargs[32:44] == struct.pack("<3I", config.vocab, MAX_NEW, len(END))
assert finish.write_spans == (span(b.state), span(b.out))
"""
    )


def test_every_buffer_has_a_stream_axis_and_every_stream_starts_idle() -> None:
    _run(
        _ENGINE
        + """
three = engine_module.DecodeEngine(weights, config, MAX_NEW, END, streams=3)
b = three.buffers
assert three.streams == 3
width = (config.heads + 2 * config.kv_heads) * config.head_dim
shapes = {
    "state": (3, kernels.STATE_SIZE), "out": (3, MAX_NEW), "x": (3, config.hidden),
    "h": (3, config.hidden), "qkv": (3, width), "o": (3, config.heads * config.head_dim),
    "act": (3, config.intermediate), "logits": (3, config.vocab),
}
for name, shape in shapes.items():
    assert tuple(getattr(b, name).shape) == shape, name
# Every layer's keys and values for every stream are one tensor, so one stream's slots in
# every layer are one view; the staging cache, one prompt's, has the same layout.
assert tuple(b.caches.shape) == (2, config.layers, 3, 32, *CACHE)
assert tuple(b.staging.shape) == (2, config.layers, 32, *CACHE)
for i in range(config.layers):
    assert b.keys[i].data_ptr() == b.caches[0, i].data_ptr()
    assert b.values[i].data_ptr() == b.caches[1, i].data_ptr()
    assert b.staging_keys[i].data_ptr() == b.staging[0, i].data_ptr()
    assert b.staging_values[i].data_ptr() == b.staging[1, i].data_ptr()
    assert tuple(b.keys[i].shape) == (3, 32, *CACHE)
    assert tuple(b.staging_keys[i].shape) == (32, *CACHE)
# Every stream starts idle: its done flag set on the device, so a step writes nothing for it.
assert b.state.cpu().tolist() == [[0, 0, 0, 1]] * 3
assert [three.phase(s) for s in range(3)] == [engine_module.StreamPhase.IDLE] * 3
for bad in (0, 33):
    with pytest.raises(ValueError, match="streams must be in"):
        engine_module.DecodeEngine(weights, config, MAX_NEW, END, streams=bad)
engine_module.DecodeEngine(weights, config, MAX_NEW, END, streams=32)
"""
    )


def test_begin_idle_place_and_load_prompt_touch_one_stream() -> None:
    _run(
        _ENGINE
        + """
three = engine_module.DecodeEngine(weights, config, MAX_NEW, END, streams=3)
b = three.buffers
generator = torch.Generator().manual_seed(2)
b.caches.copy_(torch.randn(b.caches.shape, generator=generator).to(torch.bfloat16))
before = b.caches.cpu()
three.begin(1, 41, 5)
assert b.state.cpu().tolist() == [[0, 0, 0, 1], [41, 5, 0, 0], [0, 0, 0, 1]]
phases = [three.phase(s) for s in range(3)]
assert phases == ["idle", "live", "idle"]
assert torch.equal(b.caches.cpu(), before)  # begin leaves the caches as they are
three.begin(2, 7, 0)
three.idle(1)
assert b.state.cpu().tolist() == [[0, 0, 0, 1], [0, 0, 0, 1], [7, 0, 0, 0]]
assert three.phase(1) == "idle"

# place: the staging cache's first slots go to one stream's slots, in every layer; nothing
# else changes.
staging = torch.randn(b.staging.shape, generator=generator).to(torch.bfloat16)
b.staging.copy_(staging)
three.place(2, 6)
after = b.caches.cpu()
assert torch.equal(after[:, :, 2, :6], staging[:, :, :6])
assert torch.equal(after[:, :, 2, 6:], before[:, :, 2, 6:])
assert torch.equal(after[:, :, :2], before[:, :, :2])
three.place(0, 0)  # an empty prompt copies nothing
assert torch.equal(b.caches.cpu(), after)

# load_prompt: per-layer caches into one stream, then begin.
keys, values = caches(5, generator)
three.load_prompt(0, keys, values, 41, 5)
assert b.state.cpu()[0].tolist() == [41, 5, 0, 0]
for i in range(config.layers):
    assert torch.equal(b.keys[i][0, :5].cpu(), keys[i])
    assert torch.equal(b.values[i][0, :5].cpu(), values[i])
    assert torch.equal(b.keys[i][1:].cpu(), after[0, i, 1:])
three.load_prompt(1, *caches(0), 96, 0)
assert b.state.cpu()[1].tolist() == [96, 0, 0, 0]

good_keys, good_values = caches(3)
refused = [
    ((0, good_keys[:1], good_values, 1, 3), "2 layers"),
    ((0, good_keys, good_values[:1], 1, 3), "2 layers"),
    ((0, good_keys, [v[:2] for v in good_values], 1, 3), "shape"),
    ((0, good_keys, [v[:, :1] for v in good_values], 1, 3), "shape"),
    ((0, [k.float() for k in good_keys], good_values, 1, 3), "bfloat16"),
    ((0, *caches(32), 1, 32), "length"),
    ((0, *caches(0), 1, -1), "length"),
    ((0, good_keys, good_values, -1, 3), "token"),
    ((0, good_keys, good_values, config.vocab, 3), "token"),
    ((3, good_keys, good_values, 1, 3), "stream"),
    ((-1, good_keys, good_values, 1, 3), "stream"),
]
for arguments, message in refused:
    with pytest.raises(ValueError, match=message):
        three.load_prompt(*arguments)
for call, arguments, message in (
    (three.begin, (3, 1, 3), "stream"),
    (three.begin, (0, 1, 32), "length"),
    (three.idle, (3,), "stream"),
    (three.place, (3, 4), "stream"),
    (three.place, (0, 32), "length"),
    (three.place, (0, -1), "length"),
):
    with pytest.raises(ValueError, match=message):
        call(*arguments)
assert replays() == 0
"""
    )


def test_decodes_that_cannot_fit_are_refused_before_any_replay() -> None:
    _run(
        _ENGINE
        + """
three = engine_module.DecodeEngine(weights, config, MAX_NEW, END, streams=3)
with pytest.raises(ValueError, match="no stream: call begin"):
    three.decode(1)
three.begin(0, 3, 28)  # four slots left
three.begin(2, 3, 0)
for budget in (5, (5, 0, 1)):
    with pytest.raises(ValueError, match="stream 0 from position 28 would run past 32 slots"):
        three.decode(budget)
with pytest.raises(ValueError, match="stream 2 after 0 would run past max_new 8"):
    three.decode((1, 0, MAX_NEW + 1))
for budget, message in (
    ((1, 1, 1), "stream 1 is idle: its budget must be 0"),
    ((1, 0, 0), "at least 1 for live stream 2"),
    ((1, 0), "one budget for each of 3 streams"),
    (0, "at least 1 for live stream 0"),
):
    with pytest.raises(ValueError, match=message):
        three.decode(budget)
with pytest.raises(ValueError, match="read_every"):
    three.decode(1, read_every=0)
assert replays() == 0
"""
    )


def test_streams_end_at_their_own_steps_and_a_decode_costs_its_longest() -> None:
    _run(
        _ENGINE
        + """
three = engine_module.DecodeEngine(weights, config, MAX_NEW, END, streams=3)
stepped = three
SCRIPTS.update({0: [10, 11, 96, 13, 14, 15, 16, 17], 1: [20, 21, 22, 23, 24, 25, 26, 5],
                2: [30, 31, 32, 33, 34, 35, 36, 37]})
for s in range(3):
    three.begin(s, 3, 2)
calls.clear()
# Stream 0 ends at its third step, stream 1 at its eighth; stream 2 has no end token and a
# budget of 6. The host reads every stream's state every 3 replays (one read of 3 rows of 4
# int32), never replays past the longest budget still going (3, 3, then 2 replays), and
# stops when every stream has ended or reached its budget: after 8 replays.
tokens = three.decode((8, 8, 6), read_every=3)
assert tokens == ((10, 11, 96), (20, 21, 22, 23, 24, 25, 26, 5), (30, 31, 32, 33, 34, 35))
assert replays() == 8
state_bytes = 3 * kernels.STATE_SIZE * 4
# One state read per 3 replays, then one read of the outputs (3 streams, 8 columns).
assert reads() == [state_bytes] * 3 + [3 * 8 * 4], reads()
# Stream 0 ended, stream 1 ended at its budget's last step, and stream 2 was replayed past
# its budget of 6 for stream 1: it must be begun or idled before another decode.
assert [three.phase(s) for s in range(3)] == ["ended", "ended", "overrun"]
with pytest.raises(ValueError, match=r"streams \\[2\\] were replayed past their budget"):
    three.decode(1)
three.idle(2)
with pytest.raises(ValueError, match="every stream ended at an end token or is idle"):
    three.decode(1)
assert replays() == 8
"""
    )


def test_a_stream_stopped_exactly_at_its_budget_continues() -> None:
    _run(
        _ENGINE
        + """
two = engine_module.DecodeEngine(weights, config, MAX_NEW, END, streams=2)
stepped = two
SCRIPTS.update({0: [10, 11, 12, 13, 14, 15, 16, 17], 1: [20, 96, 22, 23, 24, 25, 26, 27]})
two.load_prompt(0, *caches(2), 3, 2)
two.load_prompt(1, *caches(2), 3, 2)
calls.clear()
# The same budget for both: stream 1 ends at its second step, stream 0 stops at its third
# and stays live, so the next decode continues it from count 3.
assert two.decode(3, read_every=8) == ((10, 11, 12), (20, 96))
assert replays() == 3
assert two.phase(0) == "live" and two.phase(1) == "ended"
assert two.decode(4, read_every=8) == ((13, 14, 15, 16), ())
assert replays() == 7
assert two.buffers.state.cpu()[0].tolist() == [16, 9, 7, 0]
# Past max_new from count 7, and past the slots from position 9: refused.
with pytest.raises(ValueError, match="max_new"):
    two.decode(2)
assert replays() == 7
# A decode to exactly max_new runs.
assert two.decode(1) == ((17,), ())
assert replays() == 8
"""
    )


def test_a_smaller_second_batch_on_the_same_engine_starts_clean() -> None:
    _run(
        _ENGINE
        + """
three = engine_module.DecodeEngine(weights, config, MAX_NEW, END, streams=3)
stepped = three
SCRIPTS.update({0: [10, 96] + [0] * 6, 1: [20, 21, 22, 23, 24, 25, 26, 27],
                2: [30, 31, 32, 96, 0, 0, 0, 0]})
for s in range(3):
    three.begin(s, 3, 2)
assert three.decode((2, 4, 4)) == ((10, 96), (20, 21, 22, 23), (30, 31, 32, 96))
assert three.phase(1) == "live"
# The second batch has one clip: stream 0 is begun, the others idled, stream 1 included
# though it could continue. Only stream 0 advances; the others' rows stay as idle sets them.
SCRIPTS[0] = [40, 41, 42, 96, 0, 0, 0, 0]
three.begin(0, 3, 2)
three.idle(1)
three.idle(2)
out_before = three.buffers.out.cpu()
assert three.decode(6) == ((40, 41, 42, 96), (), ())
state = three.buffers.state.cpu().tolist()
assert state == [[96, 6, 4, 1], [0, 0, 0, 1], [0, 0, 0, 1]]
assert torch.equal(three.buffers.out.cpu()[1:], out_before[1:])
"""
    )


def test_end_tokens_are_checked_when_the_engine_is_built() -> None:
    _run(
        _ENGINE
        + """
build = engine_module.DecodeEngine
most = kernels.FINISH_MAX_END_TOKENS
assert build(weights, config, MAX_NEW, tuple(range(most))).buffers.end_tokens.cpu().tolist() == (
    list(range(most))
)
assert build(weights, config, MAX_NEW).buffers.end_tokens.cpu().tolist() == [0] * most
for bad, message in (
    (tuple(range(most + 1)), "at most 8 end tokens"),
    ((5, -1), "end token"),
    ((config.vocab,), "end token"),
):
    with pytest.raises(ValueError, match=message):
        build(weights, config, MAX_NEW, bad)
"""
    )

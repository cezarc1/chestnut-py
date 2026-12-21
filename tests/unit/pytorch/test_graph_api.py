from tests.unit.pytorch.test_generic_ops import _run

_GRAPH_FAKE = """
class _Graph:
    def __init__(self, graph_id):
        self.graph_id = graph_id

calls = []
state = {"capturing": False, "graphs": 0}

def graph_capture_begin(first, second, mode):
    calls.append(("begin", first, second, mode))
    state["capturing"] = True
    state["graphs"] += 1
    return _Graph(state["graphs"])

def graph_capture_end(graph):
    calls.append(("end", graph.graph_id))
    state["capturing"] = False

context.graph_capture_begin = graph_capture_begin
context.graph_capture_end = graph_capture_end
context.graph_replay = lambda graph: calls.append(("replay", graph.graph_id))
context.graph_reset = lambda graph: calls.append(("reset", graph.graph_id))
context.graph_enable_debug_mode = lambda graph: calls.append(("debug", graph.graph_id))
context.graph_debug_dump = lambda graph, path: calls.append(("dump", path))
context.is_capturing = lambda: state["capturing"]
context.empty_cache = lambda: calls.append(("empty_cache",))
"""


def test_accelerator_graph_drives_the_context() -> None:
    _run(
        _GRAPH_FAKE
        + """
x = torch.zeros(4, device=D)
graph = torch.accelerator.Graph()
graph.enable_debug_mode()
with graph:
    assert torch.accelerator.current_stream().is_capturing()
    x.add_(1.0)
assert not torch.accelerator.current_stream().is_capturing()
graph.replay()
graph.instantiate()
assert graph.pool() == (1, 0), graph.pool()
graph.debug_dump("/tmp/graph.json")
graph.reset()
names = [call[0] for call in calls]
assert names == ["empty_cache", "begin", "debug", "end", "replay", "dump", "reset"], calls
assert calls[1][1:3] == (0, 0)
"""
    )


def test_cache_hooks_used_by_capture_do_not_fail() -> None:
    _run(
        _GRAPH_FAKE
        + """
torch.zeros(1, device=D)
torch.accelerator.empty_cache()
torch.accelerator.empty_host_cache()
assert calls == [("empty_cache",)], calls
"""
    )


def test_replay_before_capture_and_capture_errors_are_explicit() -> None:
    _run(
        _GRAPH_FAKE
        + """
graph = torch.accelerator.Graph()
for call in (graph.replay, graph.pool):
    try:
        call()
    except RuntimeError as error:
        assert "capture" in str(error), error
    else:
        raise AssertionError("must require a completed capture")

class Refused(Exception):
    pass

def refuse(first, second, mode):
    raise Refused("no capture today")

context.graph_capture_begin = refuse
try:
    graph.capture_begin()
except Refused as error:
    assert "no capture today" in str(error)
else:
    raise AssertionError("the context's error must surface")
"""
    )


def test_optimizer_without_capturable_raises_under_capture() -> None:
    _run(
        _GRAPH_FAKE
        + """
weight = torch.nn.Parameter(torch.ones(3, device=D))
optimizer = torch.optim.Adam([weight], lr=0.1, capturable=False)
weight.grad = torch.ones(3, device=D)
graph = torch.accelerator.Graph()
try:
    with graph:
        optimizer.step()
except RuntimeError as error:
    assert "capturable" in str(error), error
else:
    raise AssertionError("capturable=False under capture must raise")
"""
    )

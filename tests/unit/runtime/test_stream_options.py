from dataclasses import replace

import pytest

from chestnut_runtime.stream_options import DEFAULT_STREAM_OPTIONS, StreamOptions

_BATCH = 64


def test_bare_options_are_the_synchronous_protocol() -> None:
    options = StreamOptions()
    assert not options.in_stream_visibility
    assert options.host_flush_requires_idle
    assert not options.async_submit
    assert not options.async_free
    assert not options.async_rng
    assert options.batch_dispatches == 1
    assert not options.sdma_transfers
    assert not options.synchronous
    assert not options.verify
    assert not options.trace


def test_contexts_default_to_the_proven_fast_paths() -> None:
    assert StreamOptions.from_environment({}) == DEFAULT_STREAM_OPTIONS
    assert DEFAULT_STREAM_OPTIONS.sdma_transfers is True
    assert (
        StreamOptions(
            in_stream_visibility=True,
            host_flush_requires_idle=False,
            async_submit=True,
            async_free=True,
            async_rng=True,
            batch_dispatches=_BATCH,
            sdma_transfers=True,
        )
        == DEFAULT_STREAM_OPTIONS
    )
    disabled = StreamOptions.from_environment({"CHESTNUT_STREAM_ASYNC_SUBMIT": "0"})
    assert (
        disabled.async_submit,
        disabled.async_free,
        disabled.async_rng,
        disabled.batch_dispatches,
    ) == (
        False,
        False,
        False,
        1,
    )
    assert disabled.in_stream_visibility
    with pytest.raises(ValueError, match="requires async_submit"):
        StreamOptions.from_environment(
            {"CHESTNUT_STREAM_ASYNC_SUBMIT": "0", "CHESTNUT_STREAM_ASYNC_FREE": "1"}
        )
    with pytest.raises(ValueError, match="requires async_submit"):
        StreamOptions.from_environment(
            {"CHESTNUT_STREAM_ASYNC_SUBMIT": "0", "CHESTNUT_STREAM_ASYNC_RNG": "1"}
        )


def test_environment_parsing_and_unknown_variable_rejected() -> None:
    options = StreamOptions.from_environment(
        {
            "CHESTNUT_STREAM_ASYNC_SUBMIT": "1",
            "CHESTNUT_STREAM_BATCH_DISPATCHES": str(_BATCH),
            "CHESTNUT_STREAM_HOST_FLUSH_REQUIRES_IDLE": "0",
            "UNRELATED": "x",
        }
    )
    assert options.async_submit
    assert options.batch_dispatches == _BATCH
    assert not options.host_flush_requires_idle
    with pytest.raises(ValueError, match="CHESTNUT_STREAM_ASYNC_SUBMT"):
        StreamOptions.from_environment({"CHESTNUT_STREAM_ASYNC_SUBMT": "1"})
    with pytest.raises(ValueError, match="0 or 1"):
        StreamOptions.from_environment({"CHESTNUT_STREAM_TRACE": "yes"})


def test_synchronous_overrides_every_fast_path() -> None:
    options = StreamOptions(
        in_stream_visibility=True,
        host_flush_requires_idle=False,
        async_submit=True,
        async_free=True,
        async_rng=True,
        batch_dispatches=_BATCH,
        sdma_transfers=True,
        synchronous=True,
        trace=True,
    ).effective()
    assert options == StreamOptions(synchronous=True, trace=True)


def test_sdma_transfers_environment_and_synchronous_override() -> None:
    assert DEFAULT_STREAM_OPTIONS.sdma_transfers is True
    enabled = StreamOptions.from_environment({"CHESTNUT_STREAM_SDMA_TRANSFERS": "1"})
    assert enabled.sdma_transfers is True
    disabled = StreamOptions.from_environment({"CHESTNUT_STREAM_SDMA_TRANSFERS": "0"})
    assert disabled.sdma_transfers is False
    without_async = StreamOptions.from_environment(
        {"CHESTNUT_STREAM_ASYNC_SUBMIT": "0", "CHESTNUT_STREAM_SDMA_TRANSFERS": "1"}
    )
    assert without_async.sdma_transfers is True
    assert without_async.async_submit is False
    with pytest.raises(ValueError, match="0 or 1"):
        StreamOptions.from_environment({"CHESTNUT_STREAM_SDMA_TRANSFERS": "2"})
    assert StreamOptions(sdma_transfers=True, synchronous=True).effective().sdma_transfers is False


@pytest.mark.parametrize(
    "changes",
    [
        {"batch_dispatches": 0},
        {"batch_dispatches": 4097, "async_submit": True},
        {"batch_dispatches": 2},
        {"async_free": True},
        {"async_rng": True},
        {"verify": True, "synchronous": True},
    ],
)
def test_invalid_combinations_raise(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="StreamOptions"):
        StreamOptions(**changes)  # ty: ignore[invalid-argument-type]


def test_batching_requires_async_free() -> None:
    with pytest.raises(ValueError, match="requires async_free"):
        StreamOptions(async_submit=True, batch_dispatches=8)
    disabled = StreamOptions.from_environment({"CHESTNUT_STREAM_ASYNC_FREE": "0"})
    assert (disabled.async_free, disabled.batch_dispatches) == (False, 1)
    assert disabled.async_submit


def test_defaults_are_exported_for_trace_and_verify_recipes() -> None:
    import chestnut_runtime  # noqa: PLC0415

    traced = replace(chestnut_runtime.DEFAULT_STREAM_OPTIONS, trace=True)
    assert traced.async_submit
    assert traced.trace

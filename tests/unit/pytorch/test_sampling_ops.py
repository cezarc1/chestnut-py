from tests.unit.pytorch.test_generic_ops import _run

_FAKE_RANDOM = """
        import random
        import struct

        from chestnut_runtime import AmdElementwiseOperation


        def fake_random(operation, output_va, count, spec):
            rng = random.Random((spec.seed << 64) + spec.offset)
            if operation is AmdElementwiseOperation.RANDOM_NORMAL:
                values = [rng.gauss(0.0, 1.0) for _ in range(count)]
            else:
                values = [rng.random() * (1.0 - 2.0**-24) for _ in range(count)]
            context.write_va(output_va, struct.pack(f"<{count}f", *values))


        context.run_amd_random = fake_random
"""


def test_topk_matches_cpu_values_and_indices() -> None:
    _run(
        """
        generator = torch.Generator().manual_seed(7)
        cases = [
            (torch.randn(3, 9, generator=generator), 4, -1),
            (torch.randn(5, 6, generator=generator).t(), 3, 0),
            (torch.tensor([[1.0, 3.0, 3.0, float("nan"), -2.0, 3.0]]), 4, 1),
            (torch.randint(-3, 3, (2, 7), generator=generator), 5, 1),
            (torch.randn(4, generator=generator), 4, 0),
        ]
        for case, (cpu, k, dim) in enumerate(cases):
            for largest in (True, False):
                values, indices = torch.topk(cpu.to(D), k, dim, largest=largest)
                expected_values, expected_indices = torch.topk(cpu, k, dim, largest=largest)
                same(values, expected_values, rtol=0, atol=0)
                picked = cpu.gather(dim, indices.cpu())
                torch.testing.assert_close(picked, expected_values, rtol=0, atol=0, equal_nan=True)
                rows = indices.cpu().movedim(dim, -1).reshape(-1, k).tolist()
                assert all(len(set(row)) == k for row in rows)
                if case in (0, 1, 4):  # no ties: CPU's indices are unique, so they must match
                    same(indices, expected_indices, rtol=0, atol=0)
        # Ties come out in index order (CPU leaves their order unspecified).
        tied = torch.tensor([[1.0, 3.0, 3.0, float("nan"), -2.0, 3.0]]).to(D)
        assert torch.topk(tied, 4)[1].tolist() == [[3, 1, 2, 5]]
        assert torch.topk(tied, 4, largest=False)[1].tolist() == [[4, 0, 1, 2]]
        empty_values, empty_indices = torch.topk(torch.randn(2, 3).to(D), 0)
        assert empty_values.shape == (2, 0) and empty_indices.dtype == torch.int64
        with pytest.raises(RuntimeError, match="out of range"):
            torch.topk(torch.randn(2, 3).to(D), 4)
        """
    )


def test_nanogpt_top_k_filter_runs_on_the_device() -> None:
    _run(
        """
        logits = torch.randn(2, 11, generator=torch.Generator().manual_seed(3))
        device = logits.to(D)
        v, _ = torch.topk(device, 4)
        device[device < v[:, [-1]]] = -float("Inf")
        v_cpu, _ = torch.topk(logits, 4)
        logits[logits < v_cpu[:, [-1]]] = -float("Inf")
        same(device, logits, rtol=0, atol=0)
        """
    )


def test_multinomial_samples_only_the_support_and_follows_the_distribution() -> None:
    _run(
        _FAKE_RANDOM
        + """
        torch.manual_seed(11)
        probs = torch.tensor([[0.0, 0.7, 0.0, 0.3], [0.25, 0.25, 0.25, 0.25]])
        draws = torch.multinomial(probs.to(D), 400, replacement=True)
        assert draws.device.type == "chestnut" and draws.dtype == torch.int64
        assert draws.shape == (2, 400)
        first = draws[0].cpu()
        assert set(first.tolist()) <= {1, 3}
        share = (first == 1).double().mean().item()
        assert 0.6 < share < 0.8, share
        counts = torch.bincount(draws[1].cpu(), minlength=4)
        assert counts.min().item() > 60, counts
        one = torch.multinomial(probs[0].to(D), 1)
        assert one.shape == (1,) and one.item() in {1, 3}
        """
    )


def test_multinomial_without_replacement_and_invalid_inputs() -> None:
    _run(
        _FAKE_RANDOM
        + """
        torch.manual_seed(5)
        probs = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.0]]).to(D)
        for _ in range(5):
            picks = torch.multinomial(probs, 4).cpu()[0].tolist()
            assert sorted(picks) == [0, 1, 2, 3], picks
        bad = [
            (torch.tensor([0.5, -0.1]), "probability tensor contains"),
            (torch.tensor([0.0, 0.0]), "invalid multinomial distribution"),
            (torch.tensor([float("nan"), 1.0]), "probability tensor contains"),
            (torch.tensor([float("inf"), 1.0]), "probability tensor contains"),
        ]
        for cpu, message in bad:
            with pytest.raises(RuntimeError, match=message):
                torch.multinomial(cpu, 1)
            with pytest.raises(RuntimeError, match=message):
                torch.multinomial(cpu.to(D), 1)
        with pytest.raises(RuntimeError, match="cannot sample"):
            torch.multinomial(probs, 6)
        """
    )


def test_topk_rejects_bad_dims_and_dtypes_and_handles_fp16_and_scalars() -> None:
    _run(
        """
        x = torch.randn(3, 4).to(D)
        for dim in (2, -3):
            with pytest.raises(IndexError, match="Dimension out of range"):
                torch.topk(x, 1, dim)
        with pytest.raises(IndexError, match="Dimension out of range"):
            torch.topk(torch.tensor(2.0).to(D), 1, 1)
        with pytest.raises(NotImplementedError, match="bool"):
            torch.topk(torch.tensor([True, False]).to(D), 1)
        half = torch.tensor([[0.5, -1.0, 2.0, 0.0, -0.0]], dtype=torch.float16)
        values, indices = torch.topk(half.to(D), 3)
        same(values, torch.topk(half, 3)[0], rtol=0, atol=0)
        assert indices.tolist() == [[2, 0, 3]]
        scalar_values, scalar_indices = torch.topk(torch.tensor(3.0).to(D), 1)
        assert scalar_values.shape == () and scalar_values.item() == 3.0
        assert scalar_indices.item() == 0
        """
    )


def test_topk_out_variant_checks_dtype_and_shape() -> None:
    _run(
        """
        x = torch.randn(2, 6).to(D)
        expected = torch.topk(x.cpu(), 3)
        values = torch.empty(0, device=D)
        indices = torch.empty(0, dtype=torch.int64, device=D)
        torch.topk(x, 3, out=(values, indices))
        same(values, expected[0], rtol=0, atol=0)
        same(indices, expected[1], rtol=0, atol=0)
        torch.topk(x, 3, out=(values, indices))
        same(values, expected[0], rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="dtype"):
            torch.topk(x, 3, out=(torch.empty(0, dtype=torch.float16, device=D), indices))
        with pytest.raises(RuntimeError, match="shape"):
            torch.topk(x, 3, out=(torch.empty(4, 3, device=D), indices))
        """
    )


def test_one_sample_without_replacement_skips_the_rank_kernel() -> None:
    _run(
        _FAKE_RANDOM
        + """
        opcodes = []
        original = context.run_amd_generic
        context.run_amd_generic = lambda op, *rest: (opcodes.append(op), original(op, *rest))[1]
        probs = torch.tensor([[0.0, 0.2, 0.8]], dtype=torch.float16).to(D)
        generator = torch.Generator(device=D).manual_seed(3)
        draw = torch.multinomial(probs, 1, generator=generator)
        assert draw.item() in {1, 2}
        from chestnut_runtime import AmdGenericOperation
        assert int(AmdGenericOperation.RANK) not in opcodes
        """
    )

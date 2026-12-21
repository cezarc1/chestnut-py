from tests.unit.pytorch.test_generic_ops import _run


def test_host_scalar_operands_are_filled_on_the_device() -> None:
    _run(
        """
        writes = []
        original = context.write_va
        context.write_va = lambda va, data: (writes.append(va), original(va, data))[1]
        cpu = torch.linspace(-1.0, 1.0, 6)
        device = cpu.to(D)
        writes.clear()
        same(2.0 - device, 2.0 - cpu)
        same(torch.rsub(device, 3), torch.rsub(cpu, 3))
        assert writes == [], writes
        """
    )


def test_pow_with_a_scalar_base_matches_cpu() -> None:
    _run(
        """
        cpu = torch.linspace(-2.0, 3.0, 7)
        device = cpu.to(D)
        same(torch.pow(0.9, device), torch.pow(0.9, cpu))
        out = torch.empty(7, device=D)
        torch.pow(2.0, device, out=out)
        same(out, torch.pow(2.0, cpu))
        try:
            torch.pow(2, torch.arange(3).to(D))
        except NotImplementedError as error:
            assert "floating" in str(error)
        else:
            raise AssertionError("integer pow(scalar, tensor) must be explicit")
        """
    )


def test_index_checks_while_capturing_stay_on_the_device() -> None:
    _run(
        """
        reads = []
        original = context.read_va
        context.read_va = lambda va, n: (reads.append(va), original(va, n))[1]
        words = []
        context.is_capturing = lambda: True
        context.capture_error_word = lambda: words[0][1] if words else None
        context.set_capture_error_word = lambda va, owner: words.append((va, owner))
        table = torch.randn(5, 3)
        device_table = table.to(D)
        reads.clear()
        rows = torch.index_select(device_table, 0, torch.tensor([4, 0, 2]).to(D))
        wrapped = device_table[torch.tensor([-1, 1]).to(D)]
        assert reads == [], reads
        assert len(words) == 1, words
        word_va, word = words[0]
        assert word.data_ptr() == word_va
        assert int.from_bytes(context._load(word_va, 8), "little") == 0
        torch.index_select(device_table, 0, torch.tensor([7]).to(D))
        assert int.from_bytes(context._load(word_va, 8), "little") == 1
        assert len(words) == 1
        context.is_capturing = lambda: False
        same(rows, torch.index_select(table, 0, torch.tensor([4, 0, 2])))
        same(wrapped, table[torch.tensor([-1, 1])])
        """
    )


def test_masked_scatter_while_capturing_reads_nothing_and_flags_a_short_source() -> None:
    _run(
        """
        reads = []
        original = context.read_va
        context.read_va = lambda va, n: (reads.append(va), original(va, n))[1]
        words = []
        context.is_capturing = lambda: True
        context.capture_error_word = lambda: words[0][1] if words else None
        context.set_capture_error_word = lambda va, owner: words.append((va, owner))
        g = torch.Generator().manual_seed(3)
        embeds = torch.randn(1, 6, 8, generator=g).to(torch.bfloat16)
        mask = torch.tensor([False, True, True, False, True, False]).reshape(1, 6, 1)
        source = torch.randn(3, 8, generator=g).to(torch.bfloat16)
        device_embeds, device_mask = embeds.to(D), mask.to(D)
        device_source = source.to(D)
        reads.clear()
        merged = device_embeds.masked_scatter(device_mask, device_source)
        assert reads == [], reads
        assert len(words) == 1, words
        word_va, word = words[0]
        assert word.data_ptr() == word_va
        assert int.from_bytes(context._load(word_va, 8), "little") == 0
        device_embeds.masked_scatter(device_mask, device_source[:2])
        assert reads == [], reads
        assert int.from_bytes(context._load(word_va, 8), "little") != 0
        assert len(words) == 1
        context.is_capturing = lambda: False
        same(merged, embeds.masked_scatter(mask, source), rtol=0, atol=0)
        """
    )

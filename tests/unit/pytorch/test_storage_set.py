from tests.unit.pytorch.test_generic_ops import _run


def test_torch_save_round_trips_device_tensors_and_shared_storage() -> None:
    _run(
        """
        import io
        cpu = torch.linspace(-1.0, 1.0, 12).reshape(3, 4)
        device = cpu.to(D)
        view = device[1:, ::2]
        buffer = io.BytesIO()
        torch.save({"full": device, "view": view, "ids": torch.arange(5).to(D)}, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, map_location="cpu")
        torch.testing.assert_close(loaded["full"], cpu, rtol=0, atol=0)
        torch.testing.assert_close(loaded["view"], cpu[1:, ::2], rtol=0, atol=0)
        storage = loaded["full"].untyped_storage().data_ptr()
        assert loaded["view"].untyped_storage().data_ptr() == storage
        assert loaded["ids"].tolist() == [0, 1, 2, 3, 4]
        """
    )


def test_set_storage_views_and_rejects_out_of_bounds_or_cross_device() -> None:
    _run(
        """
        source = torch.arange(10, dtype=torch.float32).to(D)
        target = torch.empty(0, device=D)
        target.set_(source.untyped_storage())
        assert target.shape == (10,) and target.data_ptr() == source.data_ptr()
        target.set_(source.untyped_storage(), 2, (2, 3), (3, 1))
        torch.testing.assert_close(target.cpu(), torch.arange(2, 8.0).reshape(2, 3), rtol=0, atol=0)
        for args in [(8, (3,), (1,)), (0, (2, 6), (6, 1))]:
            with pytest.raises(RuntimeError, match="out of bounds"):
                target.set_(source.untyped_storage(), *args)
        with pytest.raises(RuntimeError, match="different device"):
            target.set_(torch.zeros(4).untyped_storage())
        """
    )


def test_failed_set_leaves_the_tensor_on_its_old_storage() -> None:
    _run(
        """
        target = torch.arange(10, dtype=torch.float32).to(D)
        pointer = target.data_ptr()
        small = torch.zeros(4).to(D).untyped_storage()
        with pytest.raises(RuntimeError, match="out of bounds"):
            target.set_(small, 0, (8,), (1,))
        assert target.data_ptr() == pointer and target.shape == (10,)
        torch.testing.assert_close(target.cpu(), torch.arange(10.0), rtol=0, atol=0)
        """
    )


def test_set_without_strides_uses_contiguous_strides_like_cpu() -> None:
    _run(
        """
        source = torch.arange(10, dtype=torch.float32).to(D)
        target = torch.empty(0, device=D)
        target.set_(source.untyped_storage(), 1, (2, 3))
        expected = torch.empty(0).set_(torch.arange(10.0).untyped_storage(), 1, (2, 3))
        assert target.stride() == expected.stride() == (3, 1)
        torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)
        """
    )

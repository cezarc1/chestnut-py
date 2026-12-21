from tests.unit.pytorch.test_generic_ops import _run


def test_tied_weights_and_optimizer_references_survive_to_device_and_back() -> None:
    _run(
        """
        embed = torch.nn.Embedding(5, 3)
        head = torch.nn.Linear(3, 5, bias=False)
        head.weight = embed.weight
        model = torch.nn.ModuleDict({"embed": embed, "head": head})
        weight = embed.weight
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        weight.grad = torch.ones(5, 3)
        model.to(D)
        assert model["head"].weight is model["embed"].weight is weight
        assert weight.device.type == "chestnut" and weight.grad.device.type == "chestnut"
        assert optimizer.param_groups[0]["params"][0] is weight
        assert len(list(model.parameters())) == 1
        model.cpu()
        assert model["head"].weight is model["embed"].weight is weight
        assert weight.device.type == "cpu"
        """
    )


def test_load_state_dict_keeps_device_parameters_and_swap_limits_are_explicit() -> None:
    _run(
        """
        import weakref
        model = torch.nn.Linear(3, 2, bias=False).to(D)
        weight = model.weight
        model.load_state_dict({"weight": torch.ones(2, 3)})
        assert model.weight is weight and weight.device.type == "chestnut"
        assert weight.cpu().sum().item() == 6.0
        cpu = torch.nn.Linear(2, 2)
        watcher = weakref.ref(cpu.weight)
        with pytest.raises(RuntimeError, match="swap"):
            cpu.load_state_dict(cpu.state_dict())
        torch.__future__.set_swap_module_params_on_conversion(False)
        cpu.load_state_dict(cpu.state_dict())
        assert watcher() is cpu.weight
        """
    )

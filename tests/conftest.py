import os
from pathlib import Path
from typing import cast

import pytest
from hypothesis import settings

HARDWARE_ENV_VAR = "CHESTNUT_RUN_HARDWARE_TESTS"
HARDWARE_TEST_DIRECTORIES = (Path("tests/e2e/hardware"),)

settings.register_profile("dev", max_examples=100)
settings.register_profile("ci", max_examples=500, derandomize=True)
settings.register_profile(
    "hardware",
    max_examples=20,
    deadline=None,
    database=None,
    derandomize=True,
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


def pytest_configure(config: pytest.Config) -> None:
    if os.environ.get(HARDWARE_ENV_VAR) != "1":
        return
    workers = cast("int | str | None", config.getoption("numprocesses", default=0))
    if workers not in (None, 0, "0"):
        message = f"{HARDWARE_ENV_VAR}=1 requires serial hardware execution; rerun with -n 0"
        raise pytest.UsageError(message)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    hardware_items: list[pytest.Item] = []
    for item in items:
        in_hardware_directory = any(
            item.path.is_relative_to(config.rootpath / directory)
            for directory in HARDWARE_TEST_DIRECTORIES
        )
        if in_hardware_directory:
            item.add_marker(pytest.mark.hardware)
        if in_hardware_directory or item.get_closest_marker("hardware") is not None:
            hardware_items.append(item)

    if os.environ.get(HARDWARE_ENV_VAR) != "1":
        for item in hardware_items:
            item.add_marker(
                pytest.mark.skip(reason=f"set {HARDWARE_ENV_VAR}=1 to run hardware tests")
            )

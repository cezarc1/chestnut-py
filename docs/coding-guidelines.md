# Coding guidelines

## Data and public APIs

- Use frozen, slotted dataclasses for value objects and state snapshots. Create a replacement instead of mutating an object that another component may retain.
- Use `NamedTuple` only for genuinely positional immutable records, such as an existing tuple-based interface. It is not the default record type.
- Represent closed categories with `StrEnum`. Use exhaustive `match` statements when a new category must force updates at every consumer; do not replace simple predicates with ceremony.
- Do not pass naked dictionaries across public APIs. Use typed value objects with documented fields and invariants; dictionaries are acceptable for private, local implementation details.
- Return immutable tuple snapshots rather than exposing internal lists or other mutable containers.
- Define backend substitution points with narrow `Protocol` interfaces. Keep vendor-specific operations behind the relevant backend instead of growing a vendor-neutral interface with optional methods.

## Errors and results

- Raise an explicit exception for every unsupported operation. Never silently substitute CPU execution or return fake success.
- Use exceptions for programmer errors, violated invariants, invalid arguments, execution failures, and unsupported operations.
- Preserve useful exception context while converting errors at a public boundary. Error messages should identify the operation and the unsupported or failed capability.

## Typing and dependencies

- Annotate public and private functions, including return types, and give container contents concrete types.
- Confine `Any` to untyped external boundaries and narrow it immediately. Avoid blanket type suppressions; when one is unavoidable, use the specific code and a short reason tied to the external limitation.
- Keep private PyTorch compatibility APIs in the dedicated compatibility layer. Do not add JAX or roadmap-gated backend dependencies.
- TinyGrad is copied in for NVIDIA compute only, at a pinned commit in `chestnut_runtime/_vendor/` (the NVIDIA gate opened 2026-12-19). Reach it only through `nv_tinygrad.load`, from `nv_tinygrad`, `nv_tg_*`, `nv_compute`, `nv_launch`, `nv_queue`, `nv_transfer`, `nv_kernels` and `nv_context`. The copy is cut to what those modules can reach, decided statically by `scripts/vendor_tinygrad_closure.py`: 35 files, the hand-written ones whole and the generated definition modules (`runtime/autogen/`) trimmed to the names in `_vendor/tinygrad.keep` and the definitions those names need. The copy is modified, and every difference from upstream is in two readable files: `_vendor/tinygrad.patch` (hand edits: import lines, and `runtime/support/nv/program.py`, where `TinyELF`, `nv_flags`, `QMD` and `NVProgramData` moved out of the modules that import TinyGrad's compiler) and `_vendor/tinygrad.keep`. `scripts/vendor_tinygrad.py` reproduces the copy byte for byte from a checkout at the pinned commit plus those two files; `_vendor/tinygrad.manifest` holds each file's upstream and copy sha256. Change the copy only when NVIDIA support needs it, only through the patch or the keep-list, then re-run the script and update the manifest in the same commit. A silent edit fails `test_copy_matches_manifest`; a generated name our code starts to read fails `test_the_keep_list_is_what_the_closure_computes` until `scripts/vendor_tinygrad_closure.py --write-keep` and the vendoring script are re-run (a name built from a string at run time goes into the keep-list by hand, with its reason). Where it is used, a module the copy lacks raises `ModuleNotFoundError` and a dropped generated name `AttributeError`; six names in `runtime/support/system.py` whose imports the patch removed raise `NameError`, on the USB and generic PCI paths Chestnut never takes. The fix is to keep what is needed, never to stub it. The AMD path, `chestnut_pci` and `chestnut-smi` stay free of it; add no other TinyGrad dependency or import. `nv_memory_context` (PyTorch's context on the RTX 4090), the modules its kernel families live in (`nv_kernel_calls`, `nv_elementwise_calls`, `nv_coverage_calls`), `nv_memory_pool` and `nv_unsupported` import `nv_context` and are NVIDIA compute modules too: imported only when an NVIDIA card is opened. A kernel family that starts to run on that card goes into one of those mixins and leaves `nv_unsupported`, which lists only what is still refused.

## Linting and type checking

[ruff](https://docs.astral.sh/ruff/) (lint and format) and [ty](https://docs.astral.sh/ty/) (type checker) are the only linters and type checkers. Both are pinned in `uv.lock` and configured in the root `pyproject.toml` (`[tool.ruff]`, `[tool.ty]`); the package `pyproject.toml` files carry no separate tool configuration. Do not add Pyright, mypy, Black, or other linters.

Run everything through `uv run` so the locked versions are used:

```bash
uv run ruff check .                                   # lint
uv run ruff format --check .                          # formatting (no changes)
uv run ty check --error all --error-on-warning        # types; warnings fail, like CI
```

Fast loop while editing:

```bash
uv run ruff check --fix path/to/file.py               # apply safe lint fixes
uv run ruff format path/to/file.py                    # format in place
uv run ty check path/to/file.py                       # type check one file or directory
uv run ty check --watch                               # re-check on every save
uv run ty check --output-format concise               # one line per diagnostic, easy to grep
```

- Run the full commands above, not just single-file runs, before finishing: ty needs the whole project to see cross-module effects such as the re-exports between `chestnut_pci` and `chestnut_runtime`.
- Look up an unfamiliar diagnostic with `uv run ruff rule <CODE>` or `uv run ty explain rule <rule-name>` and fix the cause. Use `uv run ruff check --statistics .` to see which rules fire most.
- Do not use `ruff check --unsafe-fixes` without reviewing the diff (`--diff`).
- When a suppression is unavoidable, scope it to the specific rule, for example `# noqa: PLR0913` or `# ty: ignore[missing-union-attribute]`, and keep a short reason in a comment on the line above when it is not obvious. Never use a bare `# noqa` or `# ty: ignore`. ty reports unused and renamed suppressions as errors, so delete a suppression once the underlying issue is fixed.
- Upgrade the tools with `uv lock --upgrade-package ty --upgrade-package ruff && uv sync --locked`, then run the full checks. New ty releases rename rules and add checks; fix the findings in the same change instead of loosening configuration.
- Editor: `.vscode/settings.json` points Cursor/VS Code at the ty and ruff binaries in `.venv`, formats and fixes with ruff on save, and turns Pyright/Pylance diagnostics off. Run `uv sync --locked` first. If you see unresolved-import errors that `uv run ty check` does not reproduce, the editor is using the wrong interpreter: select `.venv` and reload the window.

## Tests and integration

- Add or update tests alongside the implementation, including failure behavior and public contracts. Follow the [testing guide](testing.md).
- Test doubles may verify orchestration and error propagation, but fake success is not hardware validation. Only a passing on-device test supports a hardware correctness claim.
- Do not monkeypatch global RNG, default dtype, or default device state. Use explicit local inputs and restore any unavoidable process-global registration through isolation.
- Parallelize with subagents only when file and API ownership is disjoint. Integrate all changes before running the complete lint, formatting, type, test, and build checks; a subagent's isolated checks are not integration validation.

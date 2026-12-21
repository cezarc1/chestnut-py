"""Make the TinyGrad copy in `chestnut_runtime/_vendor` from a checkout at the pinned commit.

`_vendor/tinygrad.manifest` pins the commit (line 1), then lists each file of the copy as
`<upstream sha256>  <copy sha256>  <path>`; the upstream hash is `-` for a file the patch creates.
The listed files are read from the checkout's git objects at that commit (its working tree, HEAD and
letter case do not matter) and checked against their upstream hash. `_vendor/tinygrad.patch` (the
hand edits, paths relative to `_vendor`) is applied, then each generated module named in
`_vendor/tinygrad.keep` is cut to the listed top-level definitions and every definition of the same
module they name, in upstream order and text. Every result is checked against its copy hash before
the copy replaces `_vendor/tinygrad`: a mismatch, a keep-list name the module does not define, or a
patch that does not apply changes nothing. TinyGrad's `LICENSE` goes beside the copy as
`TINYGRAD_LICENSE`. When the patch or the keep-list changes, the error names each new copy hash.
A failing `git` is reported with what it wrote to stderr.

    uv run python scripts/vendor_tinygrad.py ~/Code/tinygrad

Moving to another upstream commit is done by hand, each step checked by the script: write the
commit on the manifest's first line and as `TINYGRAD_COMMIT` in `nv_tinygrad.py`; give every
listed file its new upstream hash (`git -C <checkout> show <commit>:<path> | shasum -a 256`; the
script names the first that differs); make `tinygrad.patch` apply to the new files; run the
script, which names each new copy hash for the manifest; then run
`scripts/vendor_tinygrad_closure.py --write-keep` and this script again until
`test_the_keep_list_is_what_the_closure_computes` passes, and run the hardware acceptance.
"""

import ast
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

VENDOR_DIR = (
    Path(__file__).resolve().parents[1] / "packages/chestnut-runtime/src/chestnut_runtime/_vendor"
)
CREATED = "-"  # the upstream hash of a file the patch creates


class VendorError(Exception):
    pass


def _git(*args: str, cwd: Path) -> bytes:
    completed = subprocess.run(  # noqa: S603 - fixed git commands on local paths
        ["git", *args],  # noqa: S607 - git from PATH
        cwd=cwd,
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        msg = f"git {' '.join(args)} in {cwd}: {completed.stderr.decode().strip()}"
        raise VendorError(msg)
    return completed.stdout


def read_manifest(text: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Return the pinned commit and `(upstream sha256, copy sha256, path)` for each file."""
    commit_line, *file_lines = text.splitlines()
    entries = [line.split("  ") for line in file_lines]
    if not commit_line.startswith("commit ") or any(len(e) != 3 for e in entries):  # noqa: PLR2004
        msg = (
            "the manifest is `commit <sha>`, then `<upstream sha256>  <copy sha256>  <path>` lines"
        )
        raise VendorError(msg)
    return commit_line.removeprefix("commit "), [(up, copy, path) for up, copy, path in entries]


def read_keep(text: str) -> dict[str, list[str]]:
    """Return the names to keep per generated module: `[path]` starts one, then a name per line.

    A name ending in `*` keeps every top-level name starting with what precedes it. `#` starts a
    comment (the reason a name built at run time is listed).
    """
    keep: dict[str, list[str]] = {}
    names: list[str] | None = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.startswith("[") and line.endswith("]"):
            names = keep.setdefault(line[1:-1], [])
        elif line and names is None:
            msg = f"tinygrad.keep: {line!r} comes before any [module]"
            raise VendorError(msg)
        elif line and names is not None:
            names.append(line)
    return keep


def _binds(node: ast.stmt) -> set[str]:
    if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
        return {node.name}
    return {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _owner(node: ast.stmt) -> str | None:
    """`X.register_fields(...)` and the like belong to the definition of `X`."""
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        func = node.value.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            return func.value.id
    return None


def defined_names(source: str) -> set[str]:
    """Return every name a module's top-level statements bind."""
    return {name for node in ast.parse(source).body for name in _binds(node)}


def trim(source: str, keep: list[str], module: str) -> str:
    """Return `source` with only the definitions in `keep` and those they name, in order.

    Imports are always kept. A statement that names a kept definition only to change it (an
    `X.register_fields(...)` call) is kept with it, and what it names is kept too.
    """
    body = ast.parse(source).body
    lines = source.splitlines(keepends=True)
    binders: dict[str, list[int]] = {}
    attached: dict[str, list[int]] = {}
    for i, node in enumerate(body):
        if (owner := _owner(node)) is not None:
            attached.setdefault(owner, []).append(i)
        for name in _binds(node):
            binders.setdefault(name, []).append(i)
    wanted: set[str] = set()
    for name in keep:
        found = (
            {n for n in binders if n.startswith(name[:-1])}
            if name.endswith("*")
            else {name} & set(binders)
        )
        if not found:
            msg = f"{module} defines no {name!r} (tinygrad.keep)"
            raise VendorError(msg)
        wanted |= found
    kept = {i for i, node in enumerate(body) if isinstance(node, ast.Import | ast.ImportFrom)}
    todo = [i for name in sorted(wanted) for i in binders[name]]
    while todo:
        if (i := todo.pop()) in kept:
            continue
        kept.add(i)
        named = {n.id for n in ast.walk(body[i]) if isinstance(n, ast.Name) and n.id in binders}
        todo += [j for name in sorted(named) for j in binders[name]]
        todo += [j for name in sorted(_binds(body[i])) for j in attached.get(name, [])]
    spans = [
        (min([body[i].lineno] + [d.lineno for d in _decorators(body[i])]), body[i].end_lineno)
        for i in sorted(kept)
    ]
    taken = [line for start, end in spans for line in range(start, (end or start) + 1)]
    if len(taken) != len(set(taken)):
        msg = f"{module}: two top-level statements share a line"
        raise VendorError(msg)
    header = lines[: spans[0][0] - 1] if spans else []
    return "".join(header + [lines[n - 1] for n in taken])


def _decorators(node: ast.stmt) -> list[ast.expr]:
    if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
        return node.decorator_list
    return []


def stage(checkout: Path, staged: Path, vendor_dir: Path) -> None:
    """Write the copy described in `vendor_dir` into `staged` (`tinygrad/`, `TINYGRAD_LICENSE`)."""
    commit, entries = read_manifest((vendor_dir / "tinygrad.manifest").read_text())
    for upstream, _, path in entries:
        if upstream == CREATED:
            continue
        blob = _git("show", f"{commit}:{path}", cwd=checkout)
        if hashlib.sha256(blob).hexdigest() != upstream:
            msg = f"{path} at {commit} in {checkout} differs from the manifest's upstream sha256"
            raise VendorError(msg)
        (staged / path).parent.mkdir(parents=True, exist_ok=True)
        (staged / path).write_bytes(blob)
    _git("apply", "--whitespace=nowarn", str(vendor_dir / "tinygrad.patch"), cwd=staged)
    for path, names in read_keep((vendor_dir / "tinygrad.keep").read_text()).items():
        if not (staged / path).is_file():
            msg = f"tinygrad.keep names {path}, which the manifest does not list"
            raise VendorError(msg)
        source = (staged / path).read_bytes().decode()
        (staged / path).write_bytes(trim(source, names, path).encode())
    listed = {path for _, _, path in entries}
    on_disk = {
        f.relative_to(staged).as_posix() for f in staged.glob("tinygrad/**/*") if f.is_file()
    }
    changed = sorted(
        f"{path} (now {digest})"
        for _, want, path in entries
        if (digest := hashlib.sha256((staged / path).read_bytes()).hexdigest()) != want
    )
    if changed or on_disk != listed:
        msg = f"the result differs from the manifest: {changed or sorted(on_disk ^ listed)}"
        raise VendorError(msg)
    (staged / "TINYGRAD_LICENSE").write_bytes(_git("show", f"{commit}:LICENSE", cwd=checkout))


def vendor(checkout: Path, vendor_dir: Path = VENDOR_DIR) -> None:
    """Replace the copy in `vendor_dir` with what `stage` makes, or raise and change nothing."""
    with tempfile.TemporaryDirectory() as tmp:
        stage(checkout, Path(tmp), vendor_dir)
        if (vendor_dir / "tinygrad").exists():
            shutil.rmtree(vendor_dir / "tinygrad")
        shutil.copytree(Path(tmp) / "tinygrad", vendor_dir / "tinygrad")
        shutil.copyfile(Path(tmp) / "TINYGRAD_LICENSE", vendor_dir / "TINYGRAD_LICENSE")


if __name__ == "__main__":
    if len(sys.argv) != 2:  # noqa: PLR2004 - program name and the checkout
        sys.exit(__doc__)
    try:
        vendor(Path(sys.argv[1]).expanduser())
    except VendorError as error:
        sys.exit(f"vendor_tinygrad: {error}; nothing was changed")

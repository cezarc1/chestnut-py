"""Which TinyGrad files, and which definitions of its generated modules, the copy must hold.

Decided statically. It starts from every `load("tinygrad...")` in our code (the NVIDIA modules, the
tests and their stand-ins, these scripts) and the attributes read from what each call returns, then
follows every import in each file it keeps, at any depth in the file, except the modules in `CUT`.
A hand-written file is kept whole. A register table (`autogen/nv_regs/`) is kept whole and reached
by the literal name in an `include("dev_...", ...)` call. A generated module is kept as the names
kept code reads from it (`module.NAME`, `getattr(module, "NAME")`, `from module import NAME`); the
vendoring script adds what those definitions name. Names built from strings at run time cannot be
seen here: they are the lines of `_vendor/tinygrad.keep` that carry a `#` reason, written by hand.

    uv run python scripts/vendor_tinygrad_closure.py               # the kept set, as JSON
    uv run python scripts/vendor_tinygrad_closure.py --write-keep  # rewrite the keep-list's names

The JSON has `files` (every file of the copy) and, per generated module, `roots` (the names read
by kept code or ours, plus the hand-listed ones) and `kept` (every name the trimmed module defines).
"""

import ast
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from vendor_tinygrad import VENDOR_DIR, defined_names

REPO = Path(__file__).resolve().parents[1]
OURS = (REPO / "packages/chestnut-runtime/src/chestnut_runtime", REPO / "tests", REPO / "scripts")
GENERATED = "tinygrad/runtime/autogen/"
REGISTER_TABLES = "tinygrad/runtime/autogen/nv_regs/"
# Modules that kept files import but the copy leaves out, each only on a path NVIDIA compute never
# takes. Reaching one raises ModuleNotFoundError there.
CUT = {
    "tinygrad.device": "helpers.canonicalize_device(None) opens the default device; only "
    "TinyGrad's tensor code passes None",
    "tinygrad.runtime.support.autogen": "autogen.load generates a module only when its file is "
    "missing or REGEN is set; every generated module kept code imports is in the copy",
    "tinygrad.runtime.autogen.iokit": "System.pci_scan_bus lists PCI devices through IOKit on "
    "macOS; NVIDIA compute is handed the dock's PCI device (NvTgCard) and never scans",
    "tinygrad.runtime.autogen.corefoundation": "the same System.pci_scan_bus, for IOKit's strings",
}


@dataclass
class Kept:
    files: set[str] = field(default_factory=set)
    roots: dict[str, set[str]] = field(default_factory=dict)  # generated module path -> names


def _path(root: Path, module: str) -> str | None:
    """Return `module`'s file relative to `root`, if the copy has it."""
    base = module.replace(".", "/")
    for path in (f"{base}.py", f"{base}/__init__.py"):
        if (root / path).is_file():
            return path
    return None


def _generated(path: str) -> bool:
    return path.startswith(GENERATED) and not path.endswith("__init__.py")


def _dotted(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (base := _dotted(node.value)) is not None:
        return f"{base}.{node.attr}"
    return None


def _literal_call(node: ast.AST, name: str) -> str | None:
    """Return the first argument of a call to `name` or `x.name`, if it is a string literal."""
    if not isinstance(node, ast.Call) or not node.args:
        return None
    func = node.func
    called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    arg = node.args[0]
    if called == name and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    return None


def _reads(tree: ast.AST, aliases: dict[str, str]) -> Iterator[tuple[str, str]]:
    """Yield `(module, name)` for each `alias.name` and `getattr(alias, "name")` in `tree`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (base := _dotted(node.value)) in aliases:
            yield aliases[base], node.attr
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2  # noqa: PLR2004 - the object and the name
            and (base := _dotted(node.args[0])) in aliases
            and isinstance(attr := node.args[1], ast.Constant)
            and isinstance(attr.value, str)
        ):
            yield aliases[base], attr.value


def _propagate(tree: ast.AST, aliases: dict[str, str]) -> None:
    """Record `nv_gpu = nv_570` as another name for the module."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and (source := _dotted(node.value)) in aliases:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    aliases[target.id] = aliases[source]


def _loaded(node: ast.AST) -> str:
    """Return the module a `load("tinygrad...")` call names, or ""."""
    module = _literal_call(node, "load") or ""
    return module if module.split(".")[0] == "tinygrad" else ""


def our_uses() -> tuple[set[str], list[tuple[str, str]]]:
    """Return the modules our code loads, and `(module, name)` for each attribute read off them."""
    modules: set[str] = set()
    reads: list[tuple[str, str]] = []
    for top in OURS:
        for path in sorted(top.rglob("*.py")):
            if "_vendor" in path.parts or "load(" not in (text := path.read_text()):
                continue
            tree = ast.parse(text)
            aliases: dict[str, str] = {}
            for node in ast.walk(tree):
                if module := _loaded(node):
                    modules.add(module)
                if isinstance(node, ast.Assign) and (module := _loaded(node.value)):
                    aliases |= {t.id: module for t in node.targets if isinstance(t, ast.Name)}
                if isinstance(node, ast.Attribute) and (module := _loaded(node.value)):
                    reads.append((module, node.attr))  # `load("tinygrad...").nv_flags`
            reads += list(_reads(tree, aliases))
    return modules, reads


def _imported(
    node: ast.AST, root: Path, aliases: dict[str, str], named: list[tuple[str, str]]
) -> list[str]:
    """Return the modules `node` imports; note the aliases it binds and the names it takes."""
    if isinstance(node, ast.Import):
        aliases |= {a.asname or a.name: a.name for a in node.names}
        return [a.name for a in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
        imported = [node.module]
        package = _path(root, node.module) or ""
        inits = defined_names((root / package).read_text()) if package != "" else set()
        for a in node.names:
            if package.endswith("__init__.py") and a.name not in inits:  # a submodule
                imported.append(submodule := f"{node.module}.{a.name}")
                aliases[a.asname or a.name] = submodule
            else:
                named.append((node.module, a.name))
        return imported
    if (table := _literal_call(node, "include")) is not None:  # NVDev.include("dev_fb", arch)
        return [f"tinygrad.runtime.autogen.nv_regs.{table}"]
    if (target := _literal_call(node, "import_module")) is not None:
        return [target]
    return []


def closure(root: Path = VENDOR_DIR) -> Kept:
    """Return the files and generated names reachable in the copy at `root` (a `_vendor`)."""
    modules, reads = our_uses()
    kept = Kept()
    todo = [*sorted(modules), "tinygrad"]
    named: list[tuple[str, str]] = list(reads)
    while todo:
        module = todo.pop()
        parts = module.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]
        if (path := _path(root, module)) is None:
            msg = f"kept code imports {module}, which is not in the copy at {root}"
            raise LookupError(msg)
        if path in kept.files:
            continue
        kept.files.add(path)
        tree = ast.parse((root / path).read_text())
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            imported = _imported(node, root, aliases, named)
            todo += [m for m in imported if m.split(".")[0] == "tinygrad" and m not in CUT]
        _propagate(tree, aliases)
        named += list(_reads(tree, aliases))
    for module, name in named:
        path = _path(root, module) or ""
        trimmed = _generated(path) and not path.startswith(REGISTER_TABLES)
        if path in kept.files and trimmed and not name.startswith("__"):  # not `nv_gpu.__dict__`
            kept.roots.setdefault(path, set()).add(name)
    return kept


def _sections(text: str) -> tuple[list[str], dict[str, list[str]]]:
    """Return the keep-list's leading comment lines, and its non-blank lines per `[module]`."""
    header: list[str] = []
    sections: dict[str, list[str]] = {}
    lines = header
    for line in text.splitlines():
        if line.startswith("["):
            lines = sections.setdefault(line.strip("[]"), [])
        elif line.strip():
            lines.append(line)
    return header, sections


def hand_listed(text: str) -> dict[str, list[str]]:
    """Return the keep-list's names that carry a `#` reason: names built at run time."""
    return {
        path: [line.split("#", 1)[0].strip() for line in lines if "#" in line]
        for path, lines in _sections(text)[1].items()
    }


def keep_text(kept: Kept, old: str) -> str:
    """Return the keep-list with its computed names set to `kept.roots`, hand lines kept."""
    header, sections = _sections(old)
    out = header[:]
    for path in sorted(kept.roots.keys() | sections.keys()):
        hand = [line for line in sections.get(path, []) if "#" in line]
        listed = {line.split("#", 1)[0].strip() for line in hand}
        out += ["", f"[{path}]", *hand, *sorted(kept.roots.get(path, set()) - listed)]
    return "\n".join(out) + "\n"


def as_json(kept: Kept, root: Path = VENDOR_DIR) -> str:
    """Return the kept files and, per generated module, its roots and every name it defines."""
    hand = hand_listed((root / "tinygrad.keep").read_text())
    generated = {
        path: {
            "roots": sorted(kept.roots.get(path, set()) | set(hand.get(path, []))),
            "kept": sorted(defined_names((root / path).read_text())),
        }
        for path in sorted(kept.roots.keys() | hand.keys())
    }
    return json.dumps({"files": sorted(kept.files), "generated": generated}, indent=1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-keep"]:
        keep = VENDOR_DIR / "tinygrad.keep"
        keep.write_text(keep_text(closure(), keep.read_text()))
    elif sys.argv[1:] == []:
        print(as_json(closure()))  # noqa: T201 - the script's output
    else:
        sys.exit(__doc__)

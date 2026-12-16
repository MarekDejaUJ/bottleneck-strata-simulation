"""Completeness of the documentation: docstrings in the source and entries in the reference.

A name is public when the ``__all__`` list of a module holds the name or when the name
carries no leading underscore. ``docs/reference.md`` has one section per module under a
heading ``## `module` ``, one entry per function, class and constant under a heading
``### `name` `` and one entry per method and property under a heading
``#### `Class.member` ``. The signature block of an entry copies the header from the
source, and the block of a class lists the fields. Every argument of a function and every
public field of a class has a row in a table of the entry, with the name in a code span in
the first cell.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "ibstrata"
REFERENCE = ROOT / "docs" / "reference.md"

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
DEFINITIONS = (*FUNCTIONS, ast.ClassDef)


def _module_name(path: Path) -> str:
    parts = ["ibstrata", *path.relative_to(SOURCE).with_suffix("").parts]
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _modules() -> dict[str, tuple[str, ast.Module]]:
    """Source text and syntax tree of every module of the package."""
    out = {}
    for path in sorted(SOURCE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        out[_module_name(path)] = (text, ast.parse(text))
    return out


def _exports(tree: ast.Module) -> list[str]:
    """Names listed in ``__all__`` of a module; an empty list without ``__all__``."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets):
            return [ast.literal_eval(element) for element in node.value.elts]
    return []


def _is_public(name: str, exports: list[str]) -> bool:
    return name in exports or not name.startswith("_")


def _definitions(tree: ast.Module) -> list[ast.AST]:
    """Public functions and classes defined at the top level of a module."""
    exports = _exports(tree)
    return [node for node in tree.body
            if isinstance(node, DEFINITIONS) and _is_public(node.name, exports)]


def _constants(tree: ast.Module) -> list[tuple[str, ast.AST]]:
    """Public names assigned at the top level of a module, with the assignment."""
    exports = _exports(tree)
    out = []
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        for target in targets:
            if (isinstance(target, ast.Name) and target.id != "__all__"
                    and _is_public(target.id, exports)):
                out.append((target.id, node))
    return out


def _methods(node: ast.ClassDef) -> list[ast.AST]:
    """Public methods and properties of a class."""
    return [member for member in node.body
            if isinstance(member, FUNCTIONS) and not member.name.startswith("_")]


def _fields(node: ast.ClassDef) -> list[ast.AnnAssign]:
    """Public annotated fields of a class."""
    return [member for member in node.body
            if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name)
            and not member.target.id.startswith("_")]


def _arguments(node: ast.AST) -> list[str]:
    """Names of the arguments of a function, without ``self`` and ``cls``."""
    args = node.args
    names = [arg.arg for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]]
    names += [arg.arg for arg in (args.vararg, args.kwarg) if arg is not None]
    return [name for name in names if name not in ("self", "cls")]


def _normal(text: str) -> str:
    return " ".join(text.split())


def _header(text: str, node: ast.AST) -> str:
    """Text of a ``def`` or ``class`` statement from the keyword to the colon ending the
    header, without comments and with the white space collapsed."""
    lines = text.split("\n")
    position = sum(len(line) + 1 for line in lines[:node.lineno - 1]) + node.col_offset
    kept = []
    depth, quote = 0, ""
    while True:
        char = text[position]
        if quote:
            if char == "\\":
                kept.append(char)
                position += 1
                char = text[position]
            elif char == quote:
                quote = ""
        elif char == "#":
            position = text.index("\n", position)
            continue
        elif char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == ":" and depth == 0:
            break
        kept.append(char)
        position += 1
    return _normal("".join(kept))


def _reference() -> dict[str, dict[str, dict[str, str]]]:
    """Entries of the reference: module, then entry, then the prose and the code of the
    entry. The entry ``""`` holds the text of a module section before the first entry."""
    sections: dict[str, dict[str, dict[str, str]]] = {}
    module, entry, in_code = None, "", False
    for line in REFERENCE.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        if not in_code and line.startswith("## "):
            match = re.fullmatch(r"## `(ibstrata[\w.]*)`", line.strip())
            module, entry = (match.group(1) if match else None), ""
            if module is not None:
                sections[module] = {"": {"prose": "", "code": ""}}
            continue
        if module is None:
            continue
        if not in_code:
            match = re.fullmatch(r"#{3,4} `([\w.]+)`", line.strip())
            if match:
                entry = match.group(1)
                sections[module][entry] = {"prose": "", "code": ""}
                continue
        sections[module][entry]["code" if in_code else "prose"] += line + "\n"
    return sections


def _named(name: str, prose: str) -> bool:
    """True when a code span of the prose holds the name as a whole word."""
    word = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")
    return any(word.search(span) for span in re.findall(r"`([^`\n]+)`", prose))


def _has_row(name: str, prose: str) -> bool:
    """True when a table of the prose holds a row whose first cell is the name."""
    return re.search(rf"^\|\s*`\**{re.escape(name)}`\s*\|", prose, re.MULTILINE) is not None


MODULES = _modules()


def test_every_public_callable_and_class_has_a_docstring():
    missing = []
    for module, (_, tree) in MODULES.items():
        if ast.get_docstring(tree) is None:
            missing.append(module)
        for node in _definitions(tree):
            if ast.get_docstring(node) is None:
                missing.append(f"{module}.{node.name}")
            if isinstance(node, ast.ClassDef):
                missing += [f"{module}.{node.name}.{member.name}" for member in _methods(node)
                            if ast.get_docstring(member) is None]
    assert not missing, f"without a docstring: {missing}"


def test_every_public_name_has_an_entry_in_the_reference():
    reference = _reference()
    missing = []
    for module, (_, tree) in MODULES.items():
        if module not in reference:
            missing.append(module)
            continue
        section = reference[module]
        defined = {node.name for node in _definitions(tree)}
        defined |= {name for name, _ in _constants(tree)}
        missing += [f"{module}.{name}" for name in sorted(defined) if name not in section]
        whole = "".join(entry["prose"] for entry in section.values())
        missing += [f"{module}.{name} (exported)" for name in _exports(tree)
                    if name not in defined and not _named(name, whole)]
        for node in _definitions(tree):
            if not isinstance(node, ast.ClassDef) or node.name not in section:
                continue
            missing += [f"{module}.{node.name}.{member.name}" for member in _methods(node)
                        if f"{node.name}.{member.name}" not in section]
            code = section[node.name]["code"]
            missing += [f"{module}.{node.name}.{field.target.id}" for field in _fields(node)
                        if not re.search(rf"^\s*{field.target.id}\s*:", code, re.MULTILINE)]
    assert not missing, f"without an entry in docs/reference.md: {missing}"


def test_signatures_in_the_reference_match_the_source():
    reference = _reference()
    different = []
    for module, (text, tree) in MODULES.items():
        section = reference.get(module, {})

        def check(entry: str, signature: str, label: str, section=section) -> None:
            if entry in section and _normal(signature) not in _normal(section[entry]["code"]):
                different.append(label)

        for name, node in _constants(tree):
            check(name, ast.get_source_segment(text, node), f"{module}.{name}")
        for node in _definitions(tree):
            check(node.name, _header(text, node), f"{module}.{node.name}")
            if not isinstance(node, ast.ClassDef):
                continue
            for member in node.body:
                if isinstance(member, FUNCTIONS) and member.name == "__init__":
                    check(node.name, _header(text, member), f"{module}.{node.name}.__init__")
            for field in _fields(node):
                check(node.name, ast.get_source_segment(text, field),
                      f"{module}.{node.name}.{field.target.id}")
            for member in _methods(node):
                check(f"{node.name}.{member.name}", _header(text, member),
                      f"{module}.{node.name}.{member.name}")
    assert not different, f"signature in docs/reference.md differs from the source: {different}"


def test_every_argument_and_field_is_described_in_the_reference():
    reference = _reference()
    missing = []
    for module, (_, tree) in MODULES.items():
        section = reference.get(module, {})
        for node in _definitions(tree):
            if node.name not in section:
                continue
            prose = section[node.name]["prose"]
            if not isinstance(node, ast.ClassDef):
                missing += [f"{module}.{node.name}({name})" for name in _arguments(node)
                            if not _has_row(name, prose)]
                continue
            names = [field.target.id for field in _fields(node)]
            for member in node.body:
                if isinstance(member, FUNCTIONS) and member.name == "__init__":
                    names += _arguments(member)
            missing += [f"{module}.{node.name}({name})" for name in names
                        if not _has_row(name, prose)]
            for member in _methods(node):
                entry = f"{node.name}.{member.name}"
                if entry in section:
                    missing += [f"{module}.{entry}({name})" for name in _arguments(member)
                                if not _has_row(name, section[entry]["prose"])]
    assert not missing, f"not described in docs/reference.md: {missing}"


def test_helpers_imported_across_modules_are_in_the_reference():
    text = REFERENCE.read_text(encoding="utf-8")
    helpers = set()
    for _, tree in MODULES.values():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level or "ibstrata" in (node.module or ""):
                helpers |= {alias.name for alias in node.names
                            if alias.name.startswith("_") and not alias.name.startswith("__")}
    missing = [name for name in sorted(helpers)
               if not re.search(rf"^### `{name}`$", text, re.MULTILINE)]
    assert not missing, f"internal helpers without an entry in docs/reference.md: {missing}"

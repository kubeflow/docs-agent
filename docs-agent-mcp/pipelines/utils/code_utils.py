"""Code and manifest parsers shared by local tests and the KFP ingest image."""

import ast
import json
import re
from pathlib import PurePosixPath

import yaml


# Only source and configuration families. Documentation is indexed separately.
EXTENSIONS = set(
    "py pyi go rs java kt scala proto cpp c h hpp cs rb sql ts tsx js jsx mjs vue svelte html css scss "
    "yaml yml json jsonnet toml ini xml cfg cue sh bash ps1 tf hcl tpl ipynb".split()
)
EXCLUDED_DIRS = {
    ".git",
    ".agents",
    ".claude",
    ".codex",
    ".cursor",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "third_party",
    "generated",
    "__pycache__",
    ".venv",
    ".terraform",
    ".ipynb_checkpoints",
}
EXCLUDED_FILES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "npm-shrinkwrap.json",
    "credentials.json",
    "secrets.yaml",
    "secrets.yml",
    "owners",
    "owners_aliases",
    "contributors",
    "codeowners",
    "agents",
    "skill",
    "contributing",
    "code_of_conduct",
    "governance",
    "maintainers",
    "authors",
    "security",
    "support",
}
DECLARATIONS = {
    "go": re.compile(r"^(?:func\s+(?:\([^\n)]*\)\s*)?|type\s+)(\w+)"),
    "web": re.compile(
        r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?|class|interface|type|const)\s+([\w$]+)"
    ),
}
SENSITIVE = re.compile(
    r"(?im)^(?:[ \t]*kind:\s*['\"]?secret\b|.*-----BEGIN (?:\w+ )?PRIVATE KEY-----)"
    r"|\b(?:gh[pousr]_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{30,}|AKIA[0-9A-Z]{16})\b"
    r"|(?i:\b(?:password|client_secret|api_key|access_token)\b\s*[:=]\s*['\"][^'\"\n]{8,}['\"])"
)


def eligible(path):
    p = PurePosixPath(path.lower())
    if p.is_absolute() or ".." in p.parts or set(p.parts) & EXCLUDED_DIRS:
        return False
    if (
        p.name in EXCLUDED_FILES
        or p.stem in EXCLUDED_FILES
        or p.name.endswith((".pb.go", ".min.js", ".min.css", ".generated.go", ".gen.go", ".lock.json"))
    ):
        return False
    if p.name.startswith(("zz_generated.", ".env")) or p.parts[:2] in (
        (".github", "skills"),
        (".github", "instructions"),
        (".github", "issue_template"),
        (".github", "pull_request_template"),
    ):
        return False
    return p.suffix[1:] in EXTENSIONS or p.name.split(".")[0] in {"dockerfile", "makefile", "kustomization"}


def _unit(content, file_type, kind="", name="", namespace=""):
    return dict(
        content=content, file_type=file_type, resource_kind=kind, resource_name=name, resource_namespace=namespace
    )


def parse_yaml_documents(content, file_path=""):
    kustomize = PurePosixPath(file_path).stem.lower() == "kustomization"
    chunks = []
    for raw in re.split(r"^---[ \t]*(?:#[^\n]*)?$", content, flags=re.MULTILINE):
        raw = raw.strip()
        if not raw:
            continue
        entry = _unit(raw, "kustomize" if kustomize else "yaml")
        try:
            data = yaml.safe_load(raw)
        except (yaml.YAMLError, RecursionError, ValueError):
            # Helm and other templates are source text. Never render them.
            data = None
        if isinstance(data, dict):
            meta = data.get("metadata")
            meta = meta if isinstance(meta, dict) else {}
            for key, value in (
                ("resource_kind", data.get("kind")),
                ("resource_name", meta.get("name")),
                ("resource_namespace", meta.get("namespace")),
            ):
                if isinstance(value, str):
                    entry[key] = value
        chunks.append(entry)
    return chunks


def _declarations(content, file_path, file_type, starts):
    if not starts:
        return [_unit(content, file_type, "module", PurePosixPath(file_path).name)]
    lines = content.split("\n")
    if starts[0][0] > 0:
        starts.insert(0, (0, "module_header", PurePosixPath(file_path).name))
    chunks = []
    for i, (start, kind, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(lines)
        text = "\n".join(lines[start:end]).rstrip()
        if text:
            chunks.append(_unit(text, file_type, kind, name))
    return chunks


def parse_python_ast(content, file_path=""):
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError):
        return [_unit(content, "python")]
    kinds = {ast.FunctionDef: "function", ast.AsyncFunctionDef: "async_function", ast.ClassDef: "class"}
    starts = [
        ((node.decorator_list or [node])[0].lineno - 1, kinds[type(node)], node.name)
        for node in tree.body
        if type(node) in kinds
    ]
    return _declarations(content, file_path, "python", starts)


def parse_json_file(content, file_path=""):
    return [_unit(content, "json", name=PurePosixPath(file_path).name)]


def _parse(content, path):
    p = PurePosixPath(path)
    ext = p.suffix.lower().lstrip(".")
    if ext in {"yaml", "yml"} or p.name == "Kustomization":
        return parse_yaml_documents(content, path)
    if ext in {"py", "pyi"}:
        return parse_python_ast(content, path)
    if ext == "json":
        return parse_json_file(content, path)
    if ext == "ipynb":
        try:
            notebook = json.loads(content)
        except (ValueError, RecursionError):
            return []
        if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
            return []
        units = []
        for cell in notebook["cells"]:
            if not isinstance(cell, dict) or cell.get("cell_type") != "code":
                continue
            source = cell.get("source")
            if isinstance(source, list) and all(isinstance(line, str) for line in source):
                source = "".join(source)
            if isinstance(source, str) and source and not re.search(r"[\ud800-\udfff]", source):
                units.append(_unit(source, "notebook"))
        return units
    if ext in {"go", "ts", "tsx", "js", "jsx", "mjs"}:
        pattern = DECLARATIONS["go" if ext == "go" else "web"]
        starts = [
            (i, "declaration", match[1]) for i, line in enumerate(content.split("\n")) if (match := pattern.match(line))
        ]
        return _declarations(content, path, ext, starts)
    return [_unit(content, ext or "text", name=p.name)]


def chunk_code_file(content, file_path, chunk_size=600, chunk_overlap=60):
    """Keep source locations through splits. Notebook cells point to the file, never output lines."""
    if not 0 <= chunk_overlap < chunk_size <= 1000:
        raise ValueError("Invalid code chunk size or overlap")
    content = content.replace("\r\n", "\n")
    result = []
    cursor = 0
    line = 1
    for unit in _parse(content, file_path):
        text = unit["content"]
        notebook = unit["file_type"] == "notebook"
        if not notebook:
            offset = content.index(text, cursor)
            line += content.count("\n", cursor, offset)
            cursor = offset
        start_line = line
        pos = 0
        while pos < len(text):
            end = min(pos + chunk_size, len(text))
            # Milvus VARCHAR limits bytes, not characters. Do not truncate a code point.
            end = pos + len(text[pos:end].encode()[:2000].decode(errors="ignore"))
            if end < len(text):
                boundary = text.rfind("\n", pos + max(chunk_overlap, (end - pos) // 2), end)
                if boundary != -1:
                    end = boundary + 1
            part = text[pos:end]
            if part.strip():
                row = dict(unit, content=part)
                if not notebook:
                    row["line_start"] = line
                    row["line_end"] = line + part.rstrip("\n").count("\n")
                result.append(row)
            if end == len(text):
                break
            nxt = end - min(chunk_overlap, (end - pos) // 2)
            if not notebook:
                line += text.count("\n", pos, nxt)
            pos = nxt
        if not notebook:
            cursor += len(text)
            line = start_line + text.count("\n")
    return result

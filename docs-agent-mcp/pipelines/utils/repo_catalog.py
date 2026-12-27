"""Read the reviewed repository inventory bundled into both release images."""

from functools import lru_cache
from pathlib import Path
import re

import yaml


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError("Duplicate repository catalog key")
        return result


_NAME = re.compile(r"[a-z0-9][a-z0-9-]*/[a-z0-9_.-]+")
_FLAGS = {"enabled", "code", "issues", "pin"}


def load_catalog(path):
    raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueLoader)
    if not isinstance(raw, dict) or set(raw) != {"repositories"} or not isinstance(raw["repositories"], dict):
        raise ValueError("Expected a repositories mapping")
    entries, ids, names = {}, set(), set()
    for name, item in raw["repositories"].items():
        if not isinstance(item, dict) or set(item) - _FLAGS - {"id", "branch", "aliases"}:
            raise ValueError("Unexpected repository options")
        identity, branch = item.get("id"), item.get("branch")
        if type(identity) is not int or identity <= 0 or identity in ids:
            raise ValueError("Invalid or duplicate GitHub ID")
        if any(type(item[k]) is not bool for k in _FLAGS & item.keys()):
            raise ValueError("Repository switches must be booleans")
        if (
            not isinstance(branch, str)
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./-]*", branch)
            or ".." in branch
            or "//" in branch
            or branch.endswith(("/", ".", ".lock"))
        ):
            raise ValueError("Invalid branch")
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError("Aliases must be a list")
        for full in [name, *aliases]:
            if (
                not isinstance(full, str)
                or not _NAME.fullmatch(full)
                or full.split("/")[1] in {".", ".."}
                or full in names
            ):
                raise ValueError("Invalid or duplicate repository or alias")
            names.add(full)
        ids.add(identity)
        entries[name] = {"pin": False, "aliases": [], **item}
    return entries


@lru_cache(maxsize=1)
def _catalog():
    return load_catalog(Path(__file__).with_name("repositories.yaml"))


def repositories(corpus):
    if corpus not in ("code", "issues"):
        raise ValueError("Expected code or issues")
    return {k: v for k, v in _catalog().items() if v.get("enabled", True) and v.get(corpus, True)}


def allowed_names(corpus):
    return [s for name, item in repositories(corpus).items() for s in [name, *item["aliases"]]]


def resolve_repo(name, corpus):
    requested = name.strip().lower()
    matches = {
        canonical
        for canonical, item in repositories(corpus).items()
        for full in [canonical, *item["aliases"]]
        if requested in (full, full.split("/")[1])
    }
    if len(matches) != 1:
        raise ValueError("Unknown, disabled or ambiguous repository. Use a configured owner/repository.")
    return matches.pop()

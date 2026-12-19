"""Every source path listed in the agent area map must exist."""

import json
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AREA_MAP = json.loads((REPO_ROOT / "docs" / "agents" / "area-map.json").read_text(encoding="utf-8"))
PATHS = sorted({p for area in AREA_MAP["areas"].values() for p in area["files"]} | set(AREA_MAP["always_read"]))


@pytest.mark.parametrize("path", PATHS)
def test_area_map_path_exists(path):
    assert (REPO_ROOT / path).is_file(), f"{path} is listed in area-map.json but does not exist"

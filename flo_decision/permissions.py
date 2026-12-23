"""Research-only agent tool boundary. Never authorize a tool from a model-generated prefix."""

import os
import re

from flo_decision.client import flag
from flo_decision.routing_signals import LANES

NAMESPACE = os.getenv("POD_NAMESPACE", "docs-agent").replace("-", "_")
LANE_FN_RE = re.compile(rf"^(?:{re.escape(NAMESPACE)}__NS__)?flo_(docs|issues|code|web)_worker$")
ALLOWED = set(os.getenv("FLO_ALLOWED_SCOUTS", "docs,issues,code,web").split(","))
if not ALLOWED <= set(LANES):
    raise ValueError("unknown scout in FLO_ALLOWED_SCOUTS")
WEB_ENABLED = flag("ENABLE_WEB")


def permitted_tools(tools, web_requested):
    """Web requires server permission, an advertised function and user opt-in."""
    allowed = {}
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        function = tool.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        match = LANE_FN_RE.fullmatch(name) if isinstance(name, str) else None
        if not match or match[1] not in ALLOWED:
            continue
        if match[1] == "web" and not (WEB_ENABLED and web_requested):
            continue
        allowed.setdefault(match[1], tool)
    return list(allowed.values())

"""CPU lexical router with high-precision intent signals and conversational backoff."""

import json
import math
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "flo-decision"
# Representative task descriptions, independent of project names and eval fixtures.
CORPUS = {
    "docs": "overview support supported compatibility compatible differences versions configure defaults limits "
    "explain reference tutorial compile install configure documentation tutorial guide use enable disable settings concepts "
    "setup how deploy introduction examples upgrade options parameters workflow steps",
    "issues": "unavailable forbidden invalid rejected failed crashing broken issue issues error bug regression fails failure exception crash traceback broken "
    "timeout denied workaround report github fix resolved failing stuck logs known",
    "code": "code source implementation repository manifest manifests yaml fields field schema function "
    "class sdk definition file files controller crd argument import method",
    "web": "internet online latest blog external news public announcement comparison compare versus release web",
}


def tokens(text):
    return Counter(re.findall(r"[a-z]{3,}", text.lower()))


CENTROIDS = {lane: tokens(text) for lane, text in CORPUS.items()}


# Failure signatures are stronger evidence than nouns such as controller or argument.
_INCIDENT = re.compile(
    r"\b(?:[a-z0-9_.]*(?:error|exception|backoff|killed)|traceback|panic|forbidden|denied|"
    r"rejected|unauthorized|failed|failing|fails|hangs|stuck|timed out|refused|not found|"
    r"cannot be changed|permission denied|segmentation fault|[45]\d{2}\s+[a-z]+)\b",
    re.I,
)
_SOURCE = re.compile(
    r"\b(?:source code|schema|implementation|manifest[s]?|repository|repo|crd|"
    r"source file|code example|class definition|function definition|file path)\b|"
    r"\.(?:yaml|yml|py|go|json)\b",
    re.I,
)
_FORMAT = re.compile(r"\b(?:ya?ml|json|toml)\b", re.I)
_PROCEDURE = re.compile(
    r"\b(?:compil\w*|conver\w*|generat\w*|export\w*|configur\w*|install\w*|enabl\w*|disabl\w*)\b", re.I
)
_REFERENCE = re.compile(
    r"\b(?:what is (?:an? |the )?|what(?:'s| is) new in |tell me about |explain |"
    r"where (?:do|can|should) (?:i|we) |(?:do (?:you|we)|does it) have (?:a |an )?|"
    r"defaults?|current version|supported|supports?|compatibility|differences|"
    r"how (?:does|do|can|to)|set up|resource limits)\b",
    re.I,
)
_FOLLOWUP = re.compile(r"^(?:(?:and|but) (?:on|in|for|with)|what about|how about|same for)\b", re.I)
_EXTERNAL = re.compile(r"\b(?:compare|comparison|blog|external|announcement|news|online|internet|web)\b", re.I)


def classify(query, previous_lanes=()):
    """Return relative weights, not calibrated probabilities. Empty means defer."""
    query = query.strip()
    if _INCIDENT.search(query):
        return {"issues": 1.0}
    if _SOURCE.search(query):
        return {"code": 1.0}
    if _FORMAT.search(query):
        # A serialization target in a how-to is not a request for a repository file.
        return {"docs" if _PROCEDURE.search(query) else "code": 1.0}
    if _FOLLOWUP.search(query) and len(query.split()) <= 8:
        recent = [lane for lane in previous_lanes if lane in ("docs", "code", "issues")]
        if recent:
            return {recent[-1]: 1.0}
    features = tokens(query)
    scores = {
        lane: sum(features[t] * n for t, n in vector.items()) / math.hypot(*vector.values())
        for lane, vector in CENTROIDS.items()
    }
    if _EXTERNAL.search(query):
        scores["web"] += 1
    elif _REFERENCE.search(query) and not scores["issues"]:
        scores["docs"] += 1
    if not any(scores.values()):
        return {}
    total = sum(scores.values())
    return {lane: value / total for lane, value in scores.items()}


class DecisionHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, result):
        data = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200 if self.path == "/healthz" else 404, {"model": MODEL})

    def do_POST(self):
        if self.path != "/v1/decisions":
            return self.reply(404, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 131072:
                return self.reply(413, {})
            body = json.loads(self.rfile.read(size))
            query = body["query"]
            previous = body.get("previous_lanes", [])
            if not isinstance(previous, list) or not all(isinstance(x, str) for x in previous):
                raise ValueError
            if body["model"] != MODEL or not isinstance(query, str) or not query.strip():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self.reply(400, {})
        self.reply(200, {"model": MODEL, "scores": classify(query, previous)})


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), DecisionHandler).serve_forever()

"""GitHub core quota shared by all jobs authenticating as the same GitHub user.

The server's headers are authoritative, including requests made outside KFP.
Stop the current task rather than sleeping through the reset with a PVC lock.
"""

import math
import time
from email.utils import parsedate_to_datetime
from urllib.parse import quote, urlsplit

import requests

RESERVE = 0.20
MAX_WAIT = 15
MAX_ATTEMPTS = 4


class BudgetDeferred(RuntimeError):
    """The next scheduled or manual run can resume after the rate window."""


def _reserve(headers):
    try:
        limit = int(headers["X-RateLimit-Limit"])
        remaining = int(headers["X-RateLimit-Remaining"])
        reset = int(headers["X-RateLimit-Reset"])
    except (KeyError, TypeError, ValueError):
        return
    if remaining <= math.ceil(limit * RESERVE):
        raise BudgetDeferred(f"GitHub core reserve reached, resume after epoch {reset}")


def _retry_after(value):
    try:
        return max(1, int(value))
    except ValueError:
        try:
            return max(1, math.ceil(parsedate_to_datetime(value).timestamp() - time.time()))
        except (TypeError, ValueError, OverflowError):
            return 60


def github_get(session, url, **kwargs):
    """Bounded, same-origin reads. The caller owns authentication and session lifetime."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "api.github.com" or not parsed.path.startswith("/repos/"):
        raise ValueError("Unexpected GitHub API endpoint")
    kwargs["allow_redirects"] = False
    kwargs.setdefault("timeout", 45)
    if not getattr(session, "_flo_checked_quota", False):
        # GitHub exempts this endpoint from the primary budget. Never forward query params.
        try:
            check = session.get("https://api.github.com/rate_limit", timeout=15, allow_redirects=False)
        except requests.RequestException:
            raise BudgetDeferred("GitHub quota check unavailable") from None
        if check.status_code != 200:
            raise BudgetDeferred(f"GitHub quota check returned {check.status_code}")
        core = check.json()["resources"]["core"]
        _reserve({f"X-RateLimit-{k.title()}": core[k] for k in ("limit", "remaining", "reset")})
        session._flo_checked_quota = True

    for attempt in range(MAX_ATTEMPTS):
        delay = 2**attempt
        try:
            response = session.get(url, **kwargs)
        except (requests.Timeout, requests.ConnectionError):
            if attempt + 1 == MAX_ATTEMPTS:
                raise RuntimeError("GitHub connection failed after retries") from None
        else:
            _reserve(response.headers)
            status = response.status_code
            if status == 200:
                return response
            retry = response.headers.get("Retry-After")
            if status in (403, 429) and (retry or status == 429 or "rate limit" in response.text.lower()):
                delay = _retry_after(retry) if retry else 60
                if delay > MAX_WAIT or attempt + 1 == MAX_ATTEMPTS:
                    raise BudgetDeferred(f"GitHub throttled, retry after epoch {int(time.time()) + delay}")
            elif status < 500 or attempt + 1 == MAX_ATTEMPTS:
                raise RuntimeError(f"GitHub returned {status}, checkpoint retained")
        time.sleep(delay)
    raise RuntimeError("GitHub retry budget exhausted")


def raw_blob(owner, repository, commit, path):
    """Read a pinned public document without sending API credentials off origin."""
    url = f"https://raw.githubusercontent.com/{owner}/{repository}/{commit}/{quote(path)}"
    for attempt in range(MAX_ATTEMPTS):
        delay = 2**attempt
        try:
            response = requests.get(url, timeout=60, allow_redirects=False)
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
            if attempt + 1 == MAX_ATTEMPTS:
                raise RuntimeError("GitHub raw connection failed after retries") from None
        else:
            if response.status_code == 200:
                return response.content
            retry = response.headers.get("Retry-After")
            if response.status_code in (403, 429) or retry:
                delay = _retry_after(retry) if retry else 60
                if delay > MAX_WAIT or attempt + 1 == MAX_ATTEMPTS:
                    raise BudgetDeferred("GitHub raw download deferred")
            elif response.status_code < 500 or attempt + 1 == MAX_ATTEMPTS:
                raise RuntimeError(f"GitHub raw download failed ({response.status_code})")
        time.sleep(delay)
    raise RuntimeError("GitHub raw retry budget exhausted")

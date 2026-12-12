"""Every catalog entry dispatches to the handler it names (issue 6984667b, case 8a42e65c).

test_speaktome_catalog.py::test_paths_occur_in_source proves only that a path's text is in the server source.
This test drives each catalog entry (method, path) through meowdoku's real HTTP handler with turing's
tests/meowdoku_dispatch_probe.py (signed in as admin, behind the loopback HTTPS proxy headers) and asserts that the
handler named for it in catalog_dispatch_handlers.json ran.  A status is not enough: an unrelated fallback can answer
too, and a handler's own refusal (an unknown placeholder id, a missing field) still proves dispatch.

The map names, for each entry, the most specific function the request ran: the router a route group is handed to
(project_space:http_route) or the entry's own function (marble_photo:PhotoJobs.status).  It was built from three full
sweeps, keeping only functions every sweep ran (no comprehensions, no logging or access-check noise), so a
chosen name does not depend on timing.  Entries the server serves
inline in do_GET/do_POST, with no function of their own, are listed under "inline" and must at least not reach the
server's "unknown endpoint" fallthrough.  A catalog entry missing from the map, or a map entry missing from the
catalog, is a failure: a new entry must name its handler.

The turing checkout is TURING_REPO, or the sibling ../turing.  When TURING_REPO is set and unusable the test fails;
when it is unset and no sibling exists the tests are skipped with a warning, never silently.
"""
import json
import os
import re
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from speaktome_api import catalog  # noqa: E402

MAP = json.loads((Path(__file__).with_name("catalog_dispatch_handlers.json")).read_text(encoding="utf-8"))
HANDLERS, INLINE = MAP["handlers"], MAP["inline"]
PLACEHOLDER = "0123456789abcdef0123456789abcdef"
ENDPOINTS = catalog.ENDPOINTS


def _turing():
    given = os.environ.get("TURING_REPO")
    repo = Path(given) if given else ROOT.parent / "turing"
    if (repo / "tests" / "meowdoku_dispatch_probe.py").is_file():
        return repo
    if given:
        pytest.fail("TURING_REPO=%s has no tests/meowdoku_dispatch_probe.py: the dispatch check cannot run" % given)
    message = ("catalog dispatch check NOT RUN: no turing checkout at %s; set TURING_REPO to run it" % repo)
    warnings.warn(message)
    pytest.skip(message)


@pytest.fixture(scope="module")
def probe():
    repo = _turing()
    os.environ.setdefault("SPEAKTOME_REPO", str(ROOT))
    for extra in (repo / "tests", repo / "examples", repo):
        if str(extra) not in sys.path:
            sys.path.append(str(extra))
    from meowdoku_dispatch_probe import DispatchProbe
    with DispatchProbe(timeout=10) as running:
        yield running


def test_every_catalog_entry_names_its_handler():
    names = {e["name"] for e in ENDPOINTS}
    mapped = set(HANDLERS) | set(INLINE)
    assert not set(HANDLERS) & set(INLINE)
    assert not names - mapped, "catalog entries with no handler in catalog_dispatch_handlers.json: %s" % sorted(names - mapped)
    assert not mapped - names, "handler map entries that are not in the catalog: %s" % sorted(mapped - names)


@pytest.mark.parametrize("entry", ENDPOINTS, ids=[e["name"] for e in ENDPOINTS])
def test_catalog_entry_dispatches_to_its_handler(probe, entry):
    name = entry["name"]
    if name not in HANDLERS and name not in INLINE:
        pytest.fail("%s has no handler in catalog_dispatch_handlers.json" % name)
    path = re.sub(r"\{[^}]+\}", PLACEHOLDER, entry["path"])
    result = probe.request(entry["method"], path, https=True)
    assert b"unknown endpoint" not in result.body, (name, result.status, result.body[:200])
    if name in HANDLERS:
        assert result.called(HANDLERS[name]), (name, HANDLERS[name], result.status, sorted(set(result.calls)))
    else:
        assert result.called("Handler." + INLINE[name]), (name, INLINE[name], result.status)

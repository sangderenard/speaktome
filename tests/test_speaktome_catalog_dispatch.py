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
server's "unknown endpoint" fallthrough, and each carries route-specific evidence under "inline_evidence": a request
(headers, body) whose answer only that route gives (its status and its own error text, or a function only it calls).
Two inline routes of one verb both run do_GET/do_POST, so without that evidence a path drifting to another inline
route would still pass; test_inline_evidence_tells_routes_apart sends each route's evidence request to every other
inline route of the same verb and requires the evidence to fail there.
A catalog entry missing from the map, or a map entry missing from the
catalog, is a failure: a new entry must name its handler.

The turing checkout is TURING_REPO, or the sibling ../turing.  When TURING_REPO is set and unusable the test fails;
when it is unset and no sibling exists the dispatch tests are reported as xfail ("catalog dispatch check NOT RUN"),
an outcome that shows in the summary even when warnings are suppressed.
"""
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from speaktome_api import catalog  # noqa: E402

MAP = json.loads((Path(__file__).with_name("catalog_dispatch_handlers.json")).read_text(encoding="utf-8"))
HANDLERS, INLINE, EVIDENCE = MAP["handlers"], MAP["inline"], MAP["inline_evidence"]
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
    pytest.xfail(message)


@pytest.fixture(scope="module")
def probe():
    repo = _turing()
    os.environ.setdefault("SPEAKTOME_REPO", str(ROOT))
    for extra in (repo / "tests", repo / "examples", repo):
        if str(extra) not in sys.path:
            sys.path.append(str(extra))
    from meowdoku_dispatch_probe import DispatchProbe
    with DispatchProbe(timeout=10) as running:
        # An empty file index beside the accounts database (where server.py's [FILES] route looks), so that
        # files_search and files_summary get past "not built yet" (503) into their own functions.
        from meowdoku import file_index
        file_index.connect(Path(running.sessions.accounts_db).with_name("file_index.db")).close()
        yield running


def test_every_catalog_entry_names_its_handler():
    names = {e["name"] for e in ENDPOINTS}
    mapped = set(HANDLERS) | set(INLINE)
    assert not set(HANDLERS) & set(INLINE)
    assert not names - mapped, "catalog entries with no handler in catalog_dispatch_handlers.json: %s" % sorted(names - mapped)
    assert not mapped - names, "handler map entries that are not in the catalog: %s" % sorted(mapped - names)
    assert set(EVIDENCE) == set(INLINE), "inline entries need route-specific evidence: %s" % sorted(set(INLINE) ^ set(EVIDENCE))
    # An exception class "runs" only as its class body, when its module is first imported, which the server does
    # lazily inside whichever request comes first.  Such a pin passes or fails by test order and proves nothing
    # about the route (issue 6984667b P3b): name the function the route itself calls.
    import_only = sorted(n for n, h in HANDLERS.items() if re.search(r"Error_?$", h))
    assert not import_only, "entries pinned to an exception class, not a function their route calls: %s" % import_only
    seen = {}
    for name, evidence in EVIDENCE.items():
        key = (INLINE[name], evidence["status"], evidence.get("body_contains"), evidence.get("called"))
        assert evidence.get("body_contains") or evidence.get("called"), (name, "evidence needs body_contains or called")
        assert key not in seen, "%s and %s have the same evidence, so it cannot tell them apart" % (seen.get(key), name)
        seen[key] = name


def _path(entry):
    return re.sub(r"\{[^}]+\}", PLACEHOLDER, entry["path"])


def _evidence_request(probe, method, path, evidence):
    return probe.request(method, path, evidence.get("body"), headers=evidence.get("headers"), https=True)


def _shows(result, evidence):
    return (result.status == evidence["status"]
            and evidence.get("body_contains", "").encode("utf-8") in result.body
            and (not evidence.get("called") or result.called(evidence["called"])))


@pytest.mark.parametrize("entry", ENDPOINTS, ids=[e["name"] for e in ENDPOINTS])
def test_catalog_entry_dispatches_to_its_handler(probe, entry):
    name = entry["name"]
    if name not in HANDLERS and name not in INLINE:
        pytest.fail("%s has no handler in catalog_dispatch_handlers.json" % name)
    path = _path(entry)
    result = probe.request(entry["method"], path, https=True)
    assert b"unknown endpoint" not in result.body, (name, result.status, result.body[:200])
    if name in HANDLERS:
        assert result.called(HANDLERS[name]), (name, HANDLERS[name], result.status, sorted(set(result.calls)))
    else:
        assert result.called("Handler." + INLINE[name]), (name, INLINE[name], result.status)
        evidence = EVIDENCE[name]
        result = _evidence_request(probe, entry["method"], path, evidence)
        assert _shows(result, evidence), (name, evidence, result.status, result.body[:200])


def test_shared_router_entries_tell_apart(probe):
    """Entries handed to one router must each reach their own function: a path drifting to its sibling must fail.
    files_search and files_summary both run file_index:http_route, so each sends its request and must not run the
    other's pin (review 8d40b1c4, codex 2137)."""
    by_name = {e["name"]: e for e in ENDPOINTS}
    for name, sibling in (("files_search", "files_summary"), ("files_summary", "files_search")):
        result = probe.request(by_name[name]["method"], _path(by_name[name]), https=True)
        assert result.status == 200, (name, result.status, result.body[:200])
        assert result.called(HANDLERS[name]), (name, HANDLERS[name], sorted(set(result.calls)))
        assert not result.called(HANDLERS[sibling]), (name, "also runs", HANDLERS[sibling])


INLINE_ENTRIES = sorted((e for e in ENDPOINTS if e["name"] in INLINE), key=lambda e: e["name"])


@pytest.mark.parametrize("entry", INLINE_ENTRIES, ids=[e["name"] for e in INLINE_ENTRIES])
def test_inline_evidence_tells_routes_apart(probe, entry):
    """A path drifting to another inline route of the same verb must fail: each route's evidence request, sent to
    every other inline route of that verb, must not show the evidence there."""
    others = [e for e in INLINE_ENTRIES if e["method"] == entry["method"] and e["name"] != entry["name"]]
    if not others:
        pytest.skip("%s is the only inline %s route" % (entry["name"], entry["method"]))
    evidence = EVIDENCE[entry["name"]]
    for other in others:
        result = _evidence_request(probe, other["method"], _path(other), evidence)
        assert not _shows(result, evidence), (entry["name"], "evidence also shows at", other["name"], result.status)

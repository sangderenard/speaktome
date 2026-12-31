import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from speaktome_api import catalog  # noqa: E402

ENDPOINTS = catalog.ENDPOINTS
NAME = re.compile(r"^[a-z][a-z0-9_]{2,47}$")
TYPES = {"string", "integer", "number", "boolean", "object", "array"}
RETURNS = {"json", "png", "binary", "html", "text"}
PARAM = re.compile(r"\{([^}]+)\}")


def test_names_unique_and_well_formed():
    names = [e["name"] for e in ENDPOINTS]
    assert len(names) == len(set(names))
    for name in names:
        assert NAME.match(name), name


def test_method_path_group_summary_returns():
    seen = set()
    for e in ENDPOINTS:
        assert e["group"] in catalog.GROUPS, e["name"]
        assert e["method"] in ("GET", "POST"), e["name"]
        assert e["path"].startswith("/"), e["name"]
        key = (e["method"], e["path"])
        assert key not in seen, key
        seen.add(key)
        s = e["summary"]
        assert 0 < len(s) <= 140, e["name"]
        assert s.endswith(".") and not s.endswith(".."), e["name"]
        assert e["returns"] in RETURNS, e["name"]
        assert isinstance(e["tool"], bool) and isinstance(e["account"], bool) and isinstance(e["changes"], bool)
        cap = e["capability"]
        assert cap is None or isinstance(cap, str) or (isinstance(cap, tuple) and cap and all(isinstance(c, str) for c in cap))
    for group in catalog.GROUPS:
        assert any(e["group"] == group for e in ENDPOINTS), group


def test_path_params_match_path():
    for e in ENDPOINTS:
        assert set(PARAM.findall(e["path"])) == set(e["path_params"]), e["name"]
        for spec in e["path_params"].values():
            assert spec["type"] in TYPES and spec["description"]


def test_field_specs_and_get_has_no_body():
    for e in ENDPOINTS:
        for spec in e["query"].values():
            assert spec["type"] in ("string", "integer", "number", "boolean"), e["name"]
            assert spec["description"]
        if e["method"] == "GET":
            assert e["body"] is None, e["name"]
        body = e["body"]
        if body is not None:
            assert set(body) == {"fields", "open"}, e["name"]
            assert isinstance(body["open"], bool)
            for spec in body["fields"].values():
                assert spec["type"] in TYPES, e["name"]
                assert spec["description"]
                assert isinstance(spec.get("required", False), bool)


def test_tool_rules():
    no_prefix = ("/api/account/login", "/api/account/logout", "/api/account/signup",
                 "/api/account/preview", "/api/account/recover", "/api/account/keep", "/api/admin/", "/api/lifecycle",
                 "/api/account/admin/", "/api/spectate", "/api/share", "/api/clientlog", "/api/ready",
                 "/api/loading_", "/api/client_rays/", "/api/link/ticket/")
    no_exact = ("/api/play/identity", "/api/play/link", "/api/nodus/graph-link",
                "/api/state", "/api/action", "/api/action/batch", "/api/new", "/api/catalog", "/api/profile",
                "/api/invitations/redeem")                     # a sign-up with a password, as /api/account/signup
    for e in ENDPOINTS:
        path = e["path"]
        must_hide = path.startswith(no_prefix) or path in no_exact
        assert e["tool"] is (not must_hide), (e["name"], path)
        assert not path.startswith("/ws"), path
    by_path = {(e["method"], e["path"]): e for e in ENDPOINTS}
    assert by_path[("GET", "/api/profile/me")]["tool"] is True
    assert by_path[("GET", "/api/profile")]["tool"] is False


def test_temporary_preview_routes_are_declared_without_mcp_password_tools():
    preview = catalog.by_name()["identity_preview"]
    recover = catalog.by_name()["identity_recover"]
    keep = catalog.by_name()["identity_keep"]
    assert catalog.guest_endpoint("POST", "/api/account/preview") is preview
    assert catalog.guest_endpoint("POST", "/api/account/recover") is recover
    assert catalog.guest_endpoint("POST", "/api/account/keep") is None
    assert preview["tool"] is False and recover["tool"] is False and keep["tool"] is False
    assert preview["headers"] == recover["headers"] == keep["headers"] == {"X-Meowdoku-Preview": "1"}


def test_allowed_truth_table():
    none = {"capability": None, "account": False}
    single = {"capability": "message", "account": False}
    pair = {"capability": ("account_manage", "lifecycle_admin"), "account": False}
    acct = {"capability": None, "account": True}
    assert catalog.allowed(none, [], False)
    assert not catalog.allowed(single, [], False)
    assert catalog.allowed(single, ["message"], False)
    assert not catalog.allowed(single, ["dev_ui"], True)
    assert catalog.allowed(pair, {"lifecycle_admin"}, False)
    assert catalog.allowed(pair, ["account_manage", "x"], False)
    assert not catalog.allowed(pair, ["message"], True)
    assert not catalog.allowed(acct, [], False)
    assert catalog.allowed(acct, [], True)
    both = {"capability": "message", "account": True}
    assert not catalog.allowed(both, ["message"], False)
    assert catalog.allowed(both, ["message"], True)


def test_public_is_json_and_allowed_only_on_request():
    for e in ENDPOINTS:
        plain = catalog.public(e)
        assert "allowed" not in plain
        json.dumps(plain)
        asked = catalog.public(e, ["message"], True)
        assert asked["allowed"] is catalog.allowed(e, ["message"], True)
        json.dumps(asked)
        assert not isinstance(asked["capability"], tuple)
    pair = catalog.by_name()["control_instances"]
    assert catalog.public(pair)["capability"] == ["account_manage", "lifecycle_admin"]
    assert catalog.by_name()["messages_inbox"]["path"] == "/api/messages/inbox"


def _sources():
    base = Path(os.environ.get("TURING_REPO", str(ROOT.parent / "turing"))) / "examples" / "meowdoku" / "server.py"
    if not base.is_file():
        return None
    texts = [base.read_text(encoding="utf-8", errors="replace")]
    for delegate in ("branch_review.py", "file_index.py", "relay.py", "core_git.py", "mail.py", "fortune.py",
                     "play_identity.py", "play_link.py", "graph_link.py", "guest_review.py", "remote_connections.py", "connection_shares.py"):
        module = base.with_name(delegate)
        if module.is_file():
            texts.append(module.read_text(encoding="utf-8", errors="replace"))
    for name in ("routes.py", "reports.py", "groups.py"):
        texts.append((ROOT / "speaktome_api" / name).read_text(encoding="utf-8", errors="replace"))
    return texts


def test_paths_occur_in_source():
    """Every catalog path's text occurs somewhere in the server source.

    This proves SOURCE PRESENCE only, not dispatch: the fallbacks below search the joined text of all the
    files, so a prefix in one file and a suffix in another pass even when nothing forwards between them, and a
    path can still 404 live. A dispatch-level check (the expected handler is selected) is issue 6984667b.
    """
    texts = _sources()
    if texts is None:
        pytest.skip("the turing checkout is absent")
    joined = "\n".join(texts)
    missing = []
    for e in ENDPOINTS:
        prefix = e["path"].split("{", 1)[0]
        if prefix in joined:
            continue
        # The handlers build some paths from a base and a name list (for example /api/nodus/ plus "digest"):
        # then the parent directory and the last segment must each occur.
        parent, _, last = prefix.rstrip("/").rpartition("/")
        if parent + "/" in joined and last in joined:
            continue
        # Or a route table names the rest of the path after a base (for example /api/connections/suno/ plus "shared/tools").
        parts = prefix.rstrip("/").split("/")
        if any("/".join(parts[:k]) + "/" in joined and ('"%s"' % "/".join(parts[k:]) in joined or "'%s'" % "/".join(parts[k:]) in joined)
               for k in range(3, len(parts))):
            continue
        missing.append((e["name"], prefix))
    assert not missing, missing


def test_index_route_marks_each_endpoint_for_the_caller():
    from types import SimpleNamespace
    from speaktome_api import routes

    class Handler:
        def __init__(self, path, capabilities, user_id):
            self.path, self._capabilities, self._user = path, capabilities, user_id
            self.sent = None

        def _caps(self):
            return set(self._capabilities)

        def _principal(self):
            return SimpleNamespace(user_id=self._user)

        def _json(self, document, status=200):
            self.sent = (status, json.loads(json.dumps(document)))

    handler = Handler("/api/index", ["message"], 7)
    routes.index_route(handler, "/api/index", catalog=catalog)
    status, document = handler.sent
    rows = {e["name"]: e for e in document["endpoints"]}
    assert status == 200 and len(rows) == len(ENDPOINTS) and document["groups"] == catalog.GROUPS
    assert rows["messages_inbox"]["allowed"] is True and rows["control_instances"]["allowed"] is False
    guest = Handler("/api/index?group=messages", ["message"], None)
    routes.index_route(guest, "/api/index", catalog=catalog)
    assert {e["group"] for e in guest.sent[1]["endpoints"]} == {"messages"}
    assert not any(e["allowed"] for e in guest.sent[1]["endpoints"]), "messaging needs a signed-in account"
    for bad, code in (("/api/index?group=nothing", 404), ("/api/index?x=1", 400), ("/api/index?group=a&group=b", 400)):
        refused = Handler(bad, [], None)
        routes.index_route(refused, "/api/index", catalog=catalog)
        assert refused.sent[0] == code


def test_kiosk_entries_and_their_paths():
    kiosk = {e["name"] for e in ENDPOINTS if e["kiosk"]}
    assert kiosk == {"identity_login", "identity_logout", "identity_me", "identity_index", "identity_whoami", "photo_jobs",
                     "photo_lenses", "photo_status", "photo_image", "site_map_root", "site_place", "reports_public_list",
                     "reports_public_get", "foyer_status", "foyer_command", "foyer_receipt",
                     "chat_rooms", "chat_room", "chat_post", "chat_react", "comments_thread", "comments_post",
                     "guest_tasks", "guest_status", "guest_test_submit", "guest_post_submit",
                     "palette_state", "palette_rank", "palette_feedback", "palette_round", "palette_clear", "palette_select",
                     "messages_conversations", "messages_contacts", "messages_contacts_update", "messages_images_status",
                     "messages_images_set", "messages_image", "messages_thread", "messages_since", "messages_inbox",
                     "messages_send", "messages_ack", "messages_read", "hosted_last_word", "hosted_controls",
                     "scratch_files", "scratch_file", "scratch_change"}
    # only the session boundary, a queued foyer picture, a message in a room the role may enter (the owner, 2026-11-14:
    # every agent, guest agents and up, has a chat room), palette/message bookkeeping and the caller's own scratch file
    # (84ed051: a temporary preview keeps a cookie scratch filesystem, behind agent_scratch) change anything
    assert {e["name"] for e in ENDPOINTS if e["kiosk"] and e["changes"]} == {"identity_login", "identity_logout", "foyer_command",
                                                                          "chat_post", "chat_react", "comments_post", "guest_test_submit", "guest_post_submit",
                                                                          "palette_rank", "palette_feedback", "palette_round", "palette_clear", "palette_select",
                                                                          "messages_contacts_update", "messages_images_set", "messages_send",
                                                                          "messages_ack", "messages_read", "scratch_change"}
    found = catalog.kiosk_endpoint
    assert found("GET", "/api/whoami")["name"] == "identity_whoami"
    assert found("GET", "/site/manual/")["name"] == "site_map_root"
    assert found("GET", "/site/manual/go.html")["name"] == "site_place"
    assert found("GET", "/api/reports/public/" + "a" * 32)["name"] == "reports_public_get"
    for method, path in (("POST", "/api/whoami"), ("GET", "/site/manual/a/b.html"), ("GET", "/site/manual"),
                         ("GET", "/api/reports/" + "a" * 32), ("POST", "/api/reports"), ("POST", "/api/relay/send"),
                         ("GET", "/api/account/groups"), ("GET", "/api/whoami/extra")):
        assert found(method, path) is None, (method, path)


def test_a_kiosk_caller_is_allowed_only_kiosk_entries():
    by = catalog.by_name()
    assert catalog.allowed(by["relay_send"], [], True) and not catalog.allowed(by["relay_send"], [], True, kiosk=True)
    assert catalog.allowed(by["photo_image"], ["photo_read"], True, kiosk=True)
    assert not catalog.allowed(by["photo_image"], [], True, kiosk=True), "kiosk never replaces the capability"
    assert catalog.allowed(by["messages_send"], ["message"], True, kiosk=True)
    assert not catalog.allowed(by["messages_send"], ["view_site"], True, kiosk=True)
    # scratch_* are kiosk entries (84ed051: a temporary preview keeps cookie scratch), but kiosk never replaces agent_scratch
    assert catalog.allowed(by["scratch_change"], ["view_site", "agent_scratch"], True, kiosk=True)
    assert not catalog.allowed(by["scratch_change"], ["view_site"], True, kiosk=True), "a kiosk caller without agent_scratch"
    document = catalog.index(["view_site", "photo_read", "agent_scratch"], True, kiosk=True)
    assert document["kiosk"] is True and catalog.index(["view_site"], True)["kiosk"] is False
    assert {e["name"] for e in document["endpoints"] if e["allowed"]} == {e["name"] for e in ENDPOINTS if e["kiosk"] and e["capability"] != "message"}



def test_trial_accounts_can_explore_only_selected_read_views():
    by = catalog.by_name()
    assert all(by[name]["method"] == "GET" and not by[name]["changes"]
               for name in catalog.TRIAL_READ_ENDPOINTS)
    for name in catalog.TRIAL_READ_ENDPOINTS:
        assert catalog.allowed(by[name], ["view_site"], True, trial=True)
        if by[name]["capability"]:
            assert not catalog.allowed(by[name], [], True, trial=True)
        if by[name]["account"]:
            assert not catalog.allowed(by[name], ["view_site"], False, trial=True)
    for name in ("reports_issue_create", "reports_issue_status", "research_create",
                 "research_document", "comments_post", "chat_post"):
        assert not catalog.allowed(by[name], ["view_site", "message"], True, trial=True)
    assert catalog.allowed(by["reports_issue_create"], ["view_site"], True)
    assert not catalog.allowed(by["reports_issue_get"], ["view_site"], True, kiosk=True)
    document = catalog.index(["view_site"], True, trial=True)
    allowed = {row["name"] for row in document["endpoints"] if row["allowed"]}
    assert catalog.TRIAL_READ_ENDPOINTS <= allowed
    assert "reports_issue_create" not in allowed


def test_trial_accounts_may_submit_to_the_newsletter_but_not_decide():
    by = catalog.by_name()
    for name in ("newsletter_list", "newsletter_article", "newsletter_verify",
                 "newsletter_submit", "newsletter_edit", "newsletter_withdraw"):
        assert catalog.allowed(by[name], ["view_site"], True, trial=True), name
    for name in ("newsletter_submit", "newsletter_edit", "newsletter_withdraw"):
        assert not catalog.allowed(by[name], ["view_site"], False, trial=True), "an account is still required: " + name
        assert not catalog.allowed(by[name], ["view_site"], True, kiosk=True), name
        assert not catalog.allowed(by[name], ["view_site"], False, guest=True), name
    assert not catalog.allowed(by["newsletter_decide"], ["view_site"], True, trial=True)
    allowed = {row["name"] for row in catalog.index(["view_site"], True, trial=True)["endpoints"] if row["allowed"]}
    assert {"newsletter_submit", "newsletter_edit", "newsletter_withdraw"} <= allowed
    assert "newsletter_decide" not in allowed


def test_guest_reachable_entries_and_credentials():
    guest = {e["name"] for e in ENDPOINTS if e["guest"]}
    assert {"play_state", "play_action", "play_new", "identity_signup", "control_route", "control_lifecycle", "play_radio"} <= guest
    assert not any(e["guest"] and e["kiosk"] for e in ENDPOINTS), "kiosk entries are reachable by guests already"
    assert {e["name"]: e["credential"] for e in ENDPOINTS if e["credential"]} == {
        "identity_operator_grant": "admin_token", "control_lifecycle_admin": "admin_token", "play_client_rays_engine": "engine_secret",
        "link_ticket": "peer_grant"}
    found = catalog.guest_endpoint
    assert found("POST", "/api/action")["name"] == "play_action"
    assert found("POST", "/api/admin/lifecycle")["name"] == "control_lifecycle_admin"
    assert found("POST", "/api/link/ticket/lab")["name"] == "link_ticket"
    assert found("GET", "/api/whoami")["name"] == "identity_whoami"                     # kiosk entries too
    for method, path in (("POST", "/api/reports"), ("POST", "/api/tickets"), ("POST", "/api/obj_assets"), ("GET", "/api/log"),
                         ("POST", "/api/relay/send"), ("GET", "/api/user-files")):
        assert found(method, path) is None, (method, path)
    assert catalog.endpoint_for("GET", "/api/reports/public")["name"] == "reports_public_list"   # the literal template wins
    assert catalog.endpoint_for("POST", "/api/messages/send")["capability"] == "message"
    document = catalog.index(["view_site", "photo_read", "play"], False, guest=True)
    assert document["guest"] is True
    assert {e["name"] for e in document["endpoints"] if e["allowed"]} <= {e["name"] for e in ENDPOINTS if catalog.reachable_by_guest(e)}


def test_outbound_presence_matches_the_authenticated_server_route():
    entry = catalog.endpoint_for("POST", "/api/worldmap/presence/outbound")
    assert entry["name"] == "living_data_worldmap_outbound"
    assert entry["capability"] == "dev_ui" and entry["account"] and entry["changes"]
    assert entry["headers"] == {"X-Meowdoku-Activity": "1"}
    assert entry["body"]["fields"]["channel"]["required"]
    assert catalog.allowed(entry, ["dev_ui"], True)
    assert not catalog.allowed(entry, [], True)
    assert not catalog.allowed(entry, ["dev_ui"], False)
    assert not catalog.allowed(entry, ["dev_ui"], True, trial=True)

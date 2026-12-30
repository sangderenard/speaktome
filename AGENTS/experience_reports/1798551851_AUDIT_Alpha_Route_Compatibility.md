# Alpha route compatibility

**Date** December 29, 2026  
**Scope** Keep the current public page, shared graph, account graph, and Play contracts through alpha. This is a release verification map for the existing paths. The service rename stays outside alpha.

## Public routes and clients

| Surface | Expected contract | Observation and alpha gate |
|---|---|---|
| Apex public page | `GET https://speaktome.dev/` serves HTML. `GET /site-nav.js` serves the shared navigation module as JavaScript. | Apex returned 200 HTML titled “Pages · Meowdoku”. The module returned 200 JavaScript. The creature-build manifest URL returned a 200 loading page in HTML. If the release specifically promises a creature-build landing or manifest, verify the expected page and JSON payload through that actual public entry point. HTTP 200 alone misses the fallback. |
| Shared Nodus graph | `GET /marble-studio/graph` serves the viewer and `GET /marble-studio/api/graph` returns JSON from the native graph balancer. | Both returned 200 with their expected content types on `home.speaktome.dev` and through local TLS Apache. The apex answered the graph API URL with HTML. Use the Home origin for the observed graph contract and confirm the expected instance and advancing samples through the authorized native link when that is part of release acceptance. |
| Shared graph shader assets | `GET /marble-studio/graph-shader/edge.vert` and `edge.frag` should reach the same native graph backend. | Both returned 404 JSON through local Apache and Home. The primary native backend returned 200 plain text for both. See the narrowly scoped deployment change below. |
| Account graph publisher and viewer | `POST /api/nodus/own-graph/register` registers the publisher. `POST /api/nodus/own-graph/<id>` publishes. `GET /api/nodus/own-graph/instances` and `GET /api/nodus/own-graph/<id>` use the account's own registrations. | Anonymous list returned 401 locally and on Home. Local dispatch fixtures exercise authenticated registration, publication, account isolation and HTTPS bearer handling. An authenticated production publish was outside this check. [Publisher](../../../turing/examples/meowdoku/own_nodus_publish.py) · [Graph contract](../../../turing/examples/meowdoku/own_nodus_graph.py) |
| Public Play catalog and player | `GET /marble-studio/` serves the player. `GET /marble-studio/api/play` and `/marble-studio/api/play/offers` return JSON. The player WebSocket upgrades at `/marble-studio/api/live/ws`. | The page and both catalogs returned 200 with expected content types on Home and through local Apache. The installed rewrite sends the socket to the House gateway. The production gate for a playable release is an approved join and player action that returns a result from the selected instance. No production join or player upgrade was attempted. [Gateway](../../../nodus/tools/house_remote.py) |
| Guest identity and Play link | Portal `/api/play/identity` and `POST /api/play/link` preserve the guest and account boundary. Keep control and bulk routes bound to the admitted seat. | Loopback TLS fixtures exercised identity persistence, proxy origin, refusal of invalid credentials, and seat-bound link admission. The portal and identity-aware gateway files exercised here include untracked changes owned by the existing Play work. Their production landing and deployment remain separate gates. [Guest identity](../../../turing/examples/meowdoku/play_identity.py) · [Link allocation](../../../turing/examples/meowdoku/play_link.py) |

## Smallest independent publish candidate

Apply the existing narrow Apache rule from Turing `910fce7f90` to the installed Windows front, before the generic `/marble-studio/(.*)` gateway rewrite. The installed file lacks that rule. Turing `main` at `8966239f3` and the observed `origin/main` at `f974c3f27` both contain it. No source patch is needed. No whole-file replacement is necessary. The working copy also has other owners' Apache edits.

The rule depends on the existing `nodus-graph` balancer and a graph-page build that serves the two upstream shader paths. The installed Apache configuration passed `httpd.exe -t` before this proposed change. The owner can validate the targeted config change with the same syntax check before reload, then verify both public shader GETs return 200 plain text and that the graph and Play endpoints still return their expected content. Save the installed fragment as the rollback point. No config or service was changed in this audit. [Landing rule](../../../turing/examples/meowdoku/deploy/apache/meowdoku-proxy.conf#L161) · [Native shader routes](../../../nodus/module_library/source/tools/graph_page.cpp#L277)

## Test receipt

- Turing working tree at `8966239f3`. The installed service Python passed 51 tests in the Apache navigation, Oracle publication, account graph, game session, guest identity, and Play link suites. Apache navigation used the installed executable in an isolated loopback fixture. Play fixtures used disposable loopback TLS and local databases. The first run under system Python stopped at collection because that interpreter lacks `cryptography`. A system-Python run restricted to navigation and the game session passed 13 tests.
- Nodus working tree at `c3587bc0`. The House graph and remote gateway transport suites passed all 32 tests under system Python.
- These are mixed-working-tree tests. No files in Turing or Nodus are attributed to this audit. The public probes used GETs with no supplied credentials. No Nodus host was launched, no production user state was modified, and live lifecycle remains with the owner.

## Prompt History

> The owner asked me to send your next development plan. Turn the audit into a limited, testable compatibility map for the public page, graph, and play routes. Verify existing clients and deployments against it. Keep broad naming changes out of this publish and propose the smallest independent change only if it solves a demonstrated problem. Send progress and the first independently usable slice back to the coordinator. Live lifecycle and STM remain with the owner.

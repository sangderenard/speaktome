# Authentication service rename audit

**Date** December 28, 2026  
**Finding** A public rename is a small release. Removing the old name from maintained source, deployed protocols, and persisted state is a coordinated migration across six repositories. Erasing historical copies is separate release and repository work.

## Scope and method

Searched the checked-out commit of the outer repository and all 15 immediate child repositories for the literal `meowdoku`, case-insensitively, in file contents and paths. Compared tracked working-tree content counts, sampled additional checkouts and ignored deployment output, inspected local Git ref names and historical witnesses, and queried Windows service and scheduled-task names. The canonical `C:/dev/Powershell` path resolves to this workspace through a junction.

`git grep -Iil -F meowdoku HEAD --` counts files with matching text. `git ls-tree -r --name-only HEAD` supplies paths for a separate case-insensitive match. The last column is the union of both sets. A directory rename therefore includes binary and otherwise unrelated children whose paths contain the name. These are file counts, with each matching file counted once per repository. Future inventories should also search split spellings and inspect generated and packaged output by format.

| Repository | Inspected HEAD | Text | Path | Either |
|---|---|---:|---:|---:|
| Turing | `7800a9f78` | 1,281 | 1,406 | 1,769 |
| nogodsnomasters | `0fa24bb` | 120 | 2 | 120 |
| SpeakToMe | `ad71455` | 102 | 23 | 105 |
| Nodus | `c3587bc0` | 34 | 1 | 34 |
| spectral-analyzer | `f6a510e` | 27 | 0 | 27 |
| game_versions | `9803ba4` | 17 | 0 | 17 |
| **Total** | | **1,581** | **1,432** | **2,072** |

The ten immediate child repositories with zero HEAD matches were amp, fftfree, geometry, lfsavoider, meta-nn, pcb, pigeon, socratic, tensor-calculator, and wheelhouse. Four sampled independent checkouts under `_quarantine` also had zero HEAD matches. The 869 files under Turing's service directory account for most of its path matches. Turing also has 613 test files with matching contents, 511 test paths with matching names, and 189 content matches under `docs/hazards`. The outer repository has 58 matching files in `creature_builds/mechanical_creature`. SpeakToMe has 78 matching experience reports. These concentrations make a large part of the count mechanically tractable.

## What changes and what can break

| Surface | Evidence and migration implications |
|---|---|
| User-facing names | The word names the hosted platform and a game. Give the existing identity boundary the chosen service name. Give any retained game, puzzle, or build a descriptive product name. Review page titles, navigation, auth prompts, and MCP metadata in context. A blanket substitution would relabel game content as authentication. [Service entry point](../../../turing/examples/meowdoku/server.py) |
| Package and build paths | Turing has `examples/meowdoku`, absolute Python imports, launcher paths, build directories, test module names, CI references, and generation scripts. Rename the directory and import namespace together. Build and serve regenerated assets from the new paths. Turing and Nodus working-tree content counts differ from their HEAD counts. Turing already has edits in the server, deployment manifest, and graph code. Coordinate the rename with current owners and preserve those edits. [State paths](../../../turing/examples/meowdoku/state_paths.py) |
| Browser and API contracts | The server uses branded account, player, session, and routing cookies and `X-Meowdoku-*` headers. Guest play has a separate `__Host-meowdoku_play` cookie. Replacing names in a single release can sign users out, break script clients, and give returning guests a new identity. For a staged cutover, accept legacy inputs for a bounded period and issue the new names after normal validation. A hard cutoff instead needs coordinated client updates and an explicit reauthentication decision. Keep the current cookie protections, principals, and permission checks. [HTTP handlers](../../../turing/examples/meowdoku/server.py) · [Guest identity](../../../turing/examples/meowdoku/play_identity.py) |
| OAuth and stored keys | OAuth discovery derives its issuer and endpoints from the origin. Keep the origin stable for the rebrand if possible. A hostname change also involves OAuth client and resource configuration, redirects, and browser cookie scope. The old name is a stored streak-game key. Verify stable account IDs, permissions, game progress, and service-account grants on a restored fixture before changing persisted identifiers. Keep the existing state-root and backup/restore machinery. [OAuth discovery](../../../turing/examples/meowdoku/oauth_mcp.py#L230) · [Profile keys](../../../turing/examples/meowdoku/profiles.py#L43) · [State migration](../../../turing/examples/meowdoku/deploy/Migrate-State.ps1) |
| Nodus integration | Authenticated HTTPS graph registration and native mesh linking are distinct paths. The registration report documents per-account instance visibility. The native canvas launcher uses the established link-ticket and rendezvous routes. Validate registration, publish, and cross-account rejection separately from a real native cable and sample read. Use the supported launchers and configured authorized graph connection. [Graph registration](../../../turing/examples/meowdoku/own_nodus_graph.py) · [Nodus launcher](../../../nodus/tools/run_canvas.py) · [Signal Cabinet launcher](../../../engine_toy/run-signal-cabinet.ps1) |
| Deployment and installed state | Windows and Linux manifests, Apache proxy configuration, service-account names, environment keys, scripts, and state/job paths contain the old name. A Windows scheduled task named `Meowdoku TLS renewal only` is installed, and Apache2.4 was running at inspection. Representative scans also found references in local run configurations, generated web output, and Studio startup scripts. A Git-only change misses these surfaces. Inventory effective configuration and authorized consumers before cutover, without printing credential contents. [Instance manifest](../../../turing/examples/meowdoku/deploy/instances.json) · [Apache configuration](../../../turing/examples/meowdoku/deploy/apache/oracle-front.conf) |
| Published builds and records | The outer archive is intentionally immutable per version and includes hashes and tagged revisions. Update the Turing generator and cut newly branded versions. If literal absence from current public artifacts is required, make an explicit release decision for the old versions and their URLs. The separate game_versions repository also ships affected bundles and metadata. Treat memoranda, removal records, provenance, and any required notices as records with their own retention rules. [Build archive policy](../../../creature_builds/README.md) |

## Effort and rollout

These are cumulative planning estimates for one engineer with deployment access, a settled replacement name, the current service origin, and existing builds available. Approval and external propagation time are outside the estimates.

| Target | Estimated engineering effort | Acceptance |
|---|---|---|
| Public branding | 0.5–2 days | Current sign-in and visitor-facing pages and active generated builds show the chosen names. Existing sessions and graph clients pass smoke tests. |
| Current maintained source and build outputs | 4–8 days | Package move, imports, launcher configuration, docs, tests, and generators agree across repos. A pinned branch and output scan accounts for every remaining compatibility or historical reference. |
| Remove legacy names from the active deployment and protocols | 1–3 weeks total | Migrate state and operator/client configuration, rehearse rollback, converge old clients or reauthenticate them, retire compatibility names, and scan the resulting active sources and deployments. Separate auth hosting would expand this scope. |
| Purge history and historical copies | Separate project | Define exactly which Git histories, tags, artifacts, and archives must be rewritten or retired. A later commit cannot erase earlier commits or third-party copies. |

The history burden is evidenced by 21 matching ref names in Turing and one in Nodus, plus historical name/path witnesses including Turing `71cf794a1`, the outer repo `57c9ba30`, Nodus `6f3183e4`, and SpeakToMe `8229e76`. All 135 registered worktree entries across Turing (72), Nodus (26), the outer repo (24), and spectral-analyzer (13) point to commits with matching content. That check used registered commits, so it does not certify checkout availability or scan every worktree's uncommitted changes. History rewriting would change commit IDs, affect existing worktrees and tags, and require coordinated remote updates, fresh checkouts, and release/archive decisions. Rewriting local Git cannot reach external clones, forks, and caches. The audit favors a forward rebrand first, with a separately approved retention scope if literal removal from history is required.

This was a local source and configuration audit. It did not establish live service behavior, inventory every branch or remote, inspect browser storage, unpack archives or binaries, query private databases, or verify production deployment. No service, Nodus instance, migration, or cutover was run.

## Name and rights

U.S. copyright generally excludes names and titles. Branding can raise trademark questions where related goods or services create a likelihood of confusion. A rename addresses the branding issue. Any concerns involving specific copied artwork, code, or other material need their own provenance review. No proposed name was chosen or cleared in this audit. [U.S. Copyright Office](https://www.copyright.gov/help/faq/faq-protect.html) · [USPTO](https://www.uspto.gov/trademarks/search/likelihood-confusion)

## Prompt History

> launch an audit on how complex it would be to remove every instance of "meowdoku" in the repo and subrepos retconning it to be something else we name our authentication service so i'm not violating copyright anymore

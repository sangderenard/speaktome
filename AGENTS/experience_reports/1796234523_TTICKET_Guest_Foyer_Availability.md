# Guest foyer availability

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `4ca9a8022394490cbb0c7ff1d672e706`

## Environment

Live guest and operator MCP connections; read-only inspection of current SpeakToMe connector and Turing foyer source.

## Steps to Reproduce

Called the guest connector's supported `whoami`, `foyer`, and `api_index` tools. Retried `foyer` separately. Called operator `foyer_status` to distinguish connector failure from server state.

## Logs and Output

All guest calls failed at the external MCP SSE tunnel probe with HTTP 429 from openai.org, before reaching SpeakToMe. Operator `foyer_status` reached the service and returned HTTP 503: `the foyer is closed: no resident host is attached`. The Turing static world store returns that response when no foyer world is registered. Its existing browser host must explicitly call `reside()` to register and poll the world.

## Attempted Fixes

No service, permission, or host state changed. Recorded the two boundaries separately in ticket version 28.

## Current Status

Later on 2026-12-02 the external tunnel recovered. Trial `whoami`, `api_index`, `man`, `reports_issues_list(mine)`, `research_cases`, and `site_map_root(manual)` reached the service. The Reports index explicitly offers issue list/get and excludes issue create/status for a read-only preview. Operator review `comments_thread` correctly refused the trial with HTTP 403. Ticket version 29 records this. The foyer still returns 503 because no resident host is attached; that host and the resulting navigation remain unverified. See `todo/guest_foyer_availability.stub.md`.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done

> Before starting nontrivial work anywhere in this tree, check [`speaktome/AGENTS/experience_reports/`](speaktome/AGENTS/experience_reports/) for prior agents' reports.

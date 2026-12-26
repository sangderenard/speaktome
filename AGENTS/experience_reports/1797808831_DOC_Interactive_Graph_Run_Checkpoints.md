# Interactive graph run checkpoints

2026-12-20. Follow-up to the interactive studio run that ended before appearing on the house graph comparison page.

## Implementation

- The existing house load graph renderer is shared by the optional Nodus interactive run report. `Play.ps1` sets `HOUSE_RUN_GRAPH` to the studio's artifacts comparison page by default and assigns a fresh run ID per launch. The headless verifier keeps its existing opt-in behavior.
- The shell opens the report before loading the house. The graph clock supplies copied timing snapshots at completed boundaries about every two seconds and at normal clock stop. The report uses a separate diagnostics writer thread with only the latest offered snapshot queued. The writer has no live graph references and performs the JSON and disk work. No new graph steps are introduced.
- The existing HTML file keeps its prior pages. Each interactive run occupies one entry, updated in place. The checkpoint includes elapsed clock time, ticks, a local timestamp, topology coverage and partial or complete status. The diagnostic writer uses a nonblocking interprocess file lock and replaces the completed temporary file atomically. An abrupt exit after the first write leaves its partial checkpoint. A failure before graph creation or the first completed checkpoint may leave no entry.
- The report begins with a partial entry even if no timing snapshot is available yet. Normal shutdown finalizes it after the clock and save have completed successfully. Snapshot values are elapsed table wall time; Free tables may lack a current timing sample.

## Verification

- Standalone C++20 test `nodus/tests/graph_run_report_test.cpp` compiled with MinGW g++ and ran with a temporary page. Verified existing headless entry retention, refused concurrent writes, safe torn temporary file, initial partial entry, replacement by later checkpoints, completion and duplicate prevention. The abrupt subprocess exited with code 42 without normal shutdown and the last 71-tick entry persisted as partial.
- MSVC C++20 `/Zs` syntax-only checks passed on `nodus_headless_abi.cpp`, `house_load.cpp`, and `studio_shell.cpp`. The generated HTML script passed `node --check`. PowerShell parsed `Play.ps1` without syntax errors.
- No house launch, graph advance, shared build, push or actual artifacts page modification was made. The parent agent handles packaging and the user's next interactive check.

## Prompt history

> User's interactive run crashed and did not appear in studio-game/artifacts/nodus-graph-pages.html. Implement debugging list support for interactive runs with existing graph dump mechanism plus Play.ps1 default, including safe preservation for abrupt exit, distinguishing partial runs, no new architecture. Respect user no launch, shell only proxy, no content steps or simulation/wait; coordinate if thread safety needs APIs in headless.

> Yes, those regions are free. Keep sampling and HTML writing off critical paths, avoid blocking clock or shell. Keep graph output opt-in for headless, default for Play. Let me know once the code is ready to build.

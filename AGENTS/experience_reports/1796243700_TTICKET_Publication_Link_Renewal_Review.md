# Publication link renewal moved to paired review

**Date:** 2026-12-02 UTC  
**Ticket:** `5dd4c6f935c3465fab84913053f16216`, version 5, investigating  
**Case:** `dc150e1d9ba64fdb92de375d6183462f`, Development

## Environment

The canonical Nodus and Turing checkouts were read but not switched. A desktop worktree creation request was cancelled by the application with an explicit do-not-retry result. After the owner reminded us to use the repository checkout process, both branches were opened and edited through SpeakToMe `checkout_open`/`checkout_edit`/`checkout_commit`. Git CLI from the Windows user refuses these managed folders as dubious ownership; no global `safe.directory` setting was changed. Checkout API status and diff were used for review preparation.

## Existing source and changes

The unreviewed local Nodus candidate `555e2ac6c96912eec0c6cd9aaff257723f381846` and Turing projector candidate `bd03dd2e584778cb26122ab0c509acc9d211905f` were inspected against current defaults and ported without reworking their mechanisms. Nodus central branch `codex/renew-terminal-link-case-dc150e1d` committed as `d7d49596e52ea1c3013aeb9e35d15c3396f3d935`; Turing `codex/renew-publication-grant-case-dc150e1d` committed as `9b20d1121adae85ad44676d4f1b1c3ab3588da80`. Both checkout statuses were clean after commit.

## Verification

An isolated CMake Release build at `C:/temp/nodus-renew-build-1202` used the managed Nodus checkout, `NODUS_ENABLE_TORCH=OFF`, `NODUS_NO_DEPS=ON`, and the repository's already-built pinned OpenSSL 4.0.3. CMake reported mesh crypto ON. `link_canvas_test.exe C:/temp` exited 0 with `OK`, including the candidate stale-ticket then fresh-ticket same-graph route. `native_host_test` built, compiling the changed native console header, but its full host scenario was not run. The managed Turing checkout's `tests/test_meowdoku_federation.py` and `tests/test_publication_reconciliation.py` ran with service Python and this matching native headless/tensor build: **20 passed, 1 skipped in 23.62 s**. The skip is the adapter fixture that hardcodes a sibling `nodus/tools` path, which managed checkouts do not have. The candidate grant fixture and crypto-backed reconciliation cases passed.

The earlier ticket receipt already proves authenticated home–Oracle rejoin after manual graph recreation, with both offline releases and 5/5, 4/4 ACKs. It does **not** prove the new same-graph `link_renew` path across those hosts. That full replay and stable install/config remain separate acceptance gates.

## Review and status

SpeakToMe Nodus review `1f9d04892d4646a18539ce14ee6babfe` is open on `d7d49596...`. Turing review `0cfd03f838274385b919eb1a66561d2a` is open on `9b20d112...`, with `together_with` Nodus to preserve landing order. Ticket remains investigating. No production route, credentials, service restart or stable configuration changed.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done

> you need to use the repo checkout process for branches, or something, be careful with the system

# Turing bytes result class regression

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `56e3c3acdfa54e8a8152c7008bc133fe`

## Environment

Windows PowerShell; independent Turing repository `C:/dev/Powershell/turing` at local `main` aa487eb3, 42 commits behind `origin/main` 398cf7d2. The registered review checkout `codex/bytes-call-class-proof` at a2394e7e is tracked-clean, but its `.git` belongs to another Windows SID.

## Steps to Reproduce

Inspect `tests/test_reached_bytes_return_class.py` at `origin/main`, specifically the forged-result block of `test_two_reached_bytes_returns_use_callee_output_class`. It posts a `SOURCE_CALL_RESULT_IDENTITY` revision with a changed class and exactly the prior result's parent cells as causes.

## Logs and Output

The independent reviewer reran the follow-up head in review de588366, comment 1491: one test passed and one failed. `IdentityBook.post` refused the forged result with `REVISE without a changed source`. Current `origin/main` retains that same block; the earlier review's successful structural test alone does not establish the full regression check.

## Attempted Fixes

Read-only audit of the source, review thread, branch state, current Turing instructions, and newest hazard receipt. No compiler run or source edit.

## Current Status

Follow-up on 2026-12-02: the test now posts a fresh `INGESTION_VALUE` source cell for the deliberately forged int class and cites it alongside the original causes. The exact two-test file passed with the Nodus tensor core connected (9.05 s); `py_compile` and `git diff --check` passed. Committed as `879b64578c2e5811da483ce10f367a4dac3a0c34` and submitted review `cd66233458f74150b124b2bb6789571a`. Independent admin approval and landing were subsequently recorded at Turing main `6a142effc8b9` (PR #1707). Ticket version 8 remains investigating for the broader native result gate. See `todo/turing_bytes_result_class_regression.stub.md`.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done

> Read [`AGENT_OBSTINANCE.md`](AGENT_OBSTINANCE.md) before changing this repository.

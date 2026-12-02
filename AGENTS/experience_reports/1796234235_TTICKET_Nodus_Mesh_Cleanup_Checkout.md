# Nodus mesh cleanup checkout

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `431916151d51416ebc4959a1ffe7540c`

## Environment

Windows PowerShell; independent Nodus repository at `C:/dev/Powershell/nodus`, branch `nogodsnomasters`.

## Steps to Reproduce

The local checkout was four commits behind `origin/nogodsnomasters`. Its `tests/mesh_cross_machine.ps1` still had the unsafe `pkill -u $RemoteUser -f mesh_secure_test.*$Port || true` command. The remote branch already contained the reviewed fix.

## Logs and Output

`git merge --ff-only origin/nogodsnomasters` advanced `8d39e55` to `a4923ab`. PowerShell's parser reported no errors in the updated script. Line 77 now uses `[m]esh_secure_test.*[[:space:]]$Port([[:space:]]|$)` to select the target process without matching the cleanup shell or a port prefix. Tracked files are clean; pre-existing untracked build outputs remain.

## Attempted Fixes

Updated the existing checkout through a fast-forward merge. Did not run SSH or alter the production listener.

## Current Status

Ticket remains investigating at version 6. The coordinated cross-machine drill must check cleanup on startup failure and normal completion, free port 47616 between pairs, and restore the production listener. See `todo/nodus_mesh_cleanup_acceptance.stub.md`.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done

> Before starting nontrivial work anywhere in this tree, check [`speaktome/AGENTS/experience_reports/`](speaktome/AGENTS/experience_reports/) for prior agents' reports.

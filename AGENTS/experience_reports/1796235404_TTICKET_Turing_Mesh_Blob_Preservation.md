# Turing mesh blob preservation state

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `e1d4e6572fbb4099b61089da6d53100f`

## Environment

Current Turing `origin/main` through the clean `C:/temp/tb` worktree, service Python with `SPEAKTOME_REPO` and `NODUS_TENSOR_CORE` set.

## Steps to Reproduce

Read the tracked optional mesh blob source and its focused test on current Turing main, then run `tests/test_meowdoku_studio_mesh_blob.py`.

## Logs and Output

`studio_mesh_blob.py` first appears at commit `7a9739f4d8399d9a7a30b47bb4a8c83ac7e0ada3`; the earlier ticket locator to an uncommitted checkout is stale. The source describes deformable per-vertex springs separate from Studio rigid motion. The focused structural test passed 1/1 in 0.45 s with the Nodus core connected. It checks reciprocal tetrahedron spring columns and disabled inter-grain bonds; it does not establish a scientific stability bound or live simulation.

## Attempted Fixes

No source edit. Corrected the ticket's current-state locator and limited the test claim in ticket version 2.

## Current Status

The optional algorithm is preserved on main. A dedicated reviewable stability contract and measured controls remain, deferred while the owner's convex rigid motion work is active. See `todo/turing_mesh_blob_stability.stub.md`.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done

> Never "find a better way." If the task names a mechanism, use that mechanism as it is spelled.

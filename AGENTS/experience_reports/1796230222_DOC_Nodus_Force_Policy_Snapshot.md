# Nodus forced mesh policy snapshot

**Date:** 2026-12-02 UTC
**Title:** Atomic NMF2 policy visibility during native verification

## Overview

Ticket `227a7a3dbb2a49bc857ee8d93cea98bf` identified a real partial-policy window: Nodus wrote force revocations, allowed suites and replacement public blocks as separate visible files. Development case `4ea96db8fc6c48e2a225c2419442393f` records the required single policy view. The candidate is in the managed Nodus review checkout `codex/mesh-force-policy-snapshot` at base `d9726e33ba064b3a9e662716ce515b0a0ac238bc`; it has not landed as of this report.

## Steps Taken

- Read the current native `accept`, `known`, `current_of`, `seal` and `verify` paths, the outer `KEY_CHANGE_PROTOCOL.md` §5.3, and the existing `mesh_keys_test.cpp` rotation and force drills.
- Built cumulative revocations, suite allowance, signed record and replacement public blocks in an immutable `force-policies/<stamp>` generation. A single `force-current` replacement publishes it. A verifier and a seal operation select one generation before checking keys or suites. Legacy folders remain readable, and the old force files become a stable baseline.
- Preserved the marker-last retry: an identical signed record can complete a missing marker after its pointer switched; a complete replay or a different record is refused. A generation completed before a missing pointer can be published on retry.
- Used the pinned OpenSSL 4.0.3 headers and static library with MSVC to build the real native mesh source and `mesh_keys_test` directly in the managed checkout. The test overlaps a multi-kid, suite and replacement force accept with native verification and an observer of the published generation, then exercises both interrupted switch positions.

## Observed Behaviour

- Two final full native runs passed (`OK`), with the concurrent force observer seeing both old and new generations and zero incomplete published policies or invalid verification results. The second reported old=291, new=94, verified=193.
- An early test used one file per revoked kid inside a nested generation and hit Windows path limits. The candidate instead keeps packed revoked kids and replacement public blocks in short files inside the immutable generation. That is the mechanism in the passing runs.
- During diagnosis, the pre-existing rotation signer assertion was intermittent in this suite; another run passed its force checks while rotation reported failed signatures. The force result is not evidence that the separate rotation timing issue is solved.
- A Windows reader can briefly fail to open the pointer while it is replaced. The candidate retries that read, fails closed if it cannot recover, and retries a temporarily blocked pointer write. It never falls back to legacy force policy after a completed force marker.

## Lessons Learned

The repository's existing immutable key-set staging and one-pointer rotation pattern applies to forced policy too. Replacement public blocks must stay unpublished until the same pointer switch as revocations and suites; otherwise a new key can be trusted early. A reviewed native change and its independent acceptance are still required before lifting the protocol's quiesced-holder limitation.

## Next Steps

Submit the Nodus source and native drill for independent review. After it lands, update `KEY_CHANGE_PROTOCOL.md` with its exact tested boundary and retain a deployment-specific holder drill before claiming live force cutover.

## Prompt History

The owner asked: “can you investigate speaktome tickets that have not made it to review and help them along as a goal” and “be sure to mark tickets closed when they're done”. The supplied `C:\dev\Powershell\AGENTS.md` says: “Never ‘find a better way.’ If the task names a mechanism, use that mechanism as it is spelled.” The protocol says: “Until the holder switches policy atomically (one policy snapshot replaced by one rename, read once per verification), a forced change is safe only with the holder quiesced”.

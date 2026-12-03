# Direct forwarded bytes native gate

2026-12-02 UTC. Ticket `00489e1126154040b24d054d8665b516` remains investigating at version 5. Turing base `edfb7f47d` was used in the registered `C:/temp/tb` worktree.

The existing `tests/test_forwarded_local_bytes.py` passed 14/14. A local two-case native owned-result test then reproduced a missing public result port for both `return bytes(out)` and `b = bytes(out); return b` in a direct `root(data) -> mk(data)` call. Both stop at `public_owned_sequence_returns` before Fortran emission. The test is work in progress and failing; it is not evidence of a native run.

Trace of existing concordance: specialized `mk` retains the bytes materialization, sequence selection, and `LOCAL_NEW` lifetime. `source_owned_record_writes._primitive_writes` refuses at the exact append class gate because the authored bytes-iteration loop item `x` has no matching `SOURCE_VALUE_CLASS` fact. This blocks the child `LOCAL_BYTEARRAY_RETURN` and then the caller `FORWARDED_LOCAL_BYTES_RETURN`. The issue note records this first missing proof. See Turing hazard `docs/hazards/20261202T191645Z_codex-bytes-result-class-regression-1202.md`.

The book had `builtins.int` callsite iterable facts for value 1 in two sibling lexical forks, but the append argument was value 1 in a third fork. The current class matcher correctly refused to treat those as the same origin. The candidate now derives the loop target class from the exact generic iterable's `bytes`/`bytearray` source class before the later read-scope fork. It also admits a named immutable snapshot return through its exact conversion origin after the existing last-write guard.

On `codex/forwarded-bytes-native-return`, both new public owned Fortran native tests pass: zero concordance findings, empty/binary/256-byte inputs, 12 native routes per variant and zero fallback. The focused suite passed 30 tests. Three adjacent nominal-class native tests fail identically on untouched main; three other native cases passed. The Turing hazard receipt is `docs/hazards/20261202T191645Z_codex-forwarded-bytes-native-return.md`.

Commit `438024525821bafc991df355ec43075e83698bee` is pushed. GitHub PR `sangderenard/Turing#1709` is open, mergeable, and its `review-gate` check succeeded. SpeakToMe review `4dd25028fb384effb0dc9af80766fd42` was admin-approved at `1796240140.6205993` (ticket version 6); `reviews_standing` says accepted. The PR is still open and unmerged and the review has no `landed_at`. The ticket service permits only `open`, `investigating`, or `resolved`; it remains investigating until landing and current-main verification, then should be closed if the exact acceptance holds.

Final reconciliation: the review landed at `1796240212.2754285`, and PR #1709 merged at `a28d40e82a1d0e0727f98f6b0d3cca88a39969dd`. Current Turing main `53c0e1f7fe538c748a7e62d22c8102d345320232` contains the candidate as an ancestor; the four candidate files have no diff against main. The canonical main checkout ran `pytest -q tests/test_forwarded_local_bytes.py tests/test_local_bytearray_return.py` with service Python, `SPEAKTOME_REPO`, and `NODUS_TENSOR_CORE`: **17 passed in 67.26 s**. This covers the direct and named native result probes plus mutation-after-conversion refusals. Ticket version 7 is **resolved**.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal
>
> be sure to mark tickets closed when they're done
>
> your ideas are bad

The user supplied `C:\dev\Powershell\AGENTS.md`, including its instruction to use existing systems and measure before claiming success.

## Next Steps

None for this ticket. The separate full LZ encoder and other nominal-class failures retain their own tickets.

# Matched light-table gobo estimator audit

**Date:** 2026-12-06 UTC
**Title:** Matched native T5 and GPU caustic photo receipt

## Scope

Compare the current Studio three-laser prism/lens/aperture/gobo fixture through the existing GPU caustic-photo path and the new exact-context native T5 camera path.

## Methodology

Used the same `engine_toy/artifacts/light-table-native-worker-gate/payload.npz` and fixture, emitter, and 128 px camera declarations in two configs. Only `camera_estimator=native-t5` differs. Ran the GPU worker for 12 epochs and the native worker for one full three-band sensor sweep. Inspected raw `linear_rgb_exposure`, not only tone-mapped previews. Exact commands and output paths are in `engine_toy/LIGHT_TABLE_CONTINUATION.md` and the ignored artifact directory.

## Detailed Observations

The GPU path completed 98,304 sensor sites and showed compact screen hits near `(row,column)=(65,59),(64,67),(65,76)` for red, green and blue. The native T5 path completed 49,152 sensor roots, fired T5, and reported zero connection overflow, but all 16,384 pixels were positive. Its 7×7 patches at the GPU spots contained broad green field values without the corresponding localized colored peaks. Both prepared one prism, one lens and five apertures from 11,754 effective scene triangles. The GPU image samples and native image samples differ, so this does not establish absolute radiometric parity.

The native worker currently uses CPU `run_t5_allpairs`; it traces native forward photon rows for diagnostics but does not merge them into its sensor image. The existing GPU VCM merge shader cannot be enabled on this full fixture because native GPU T1/T3 rejects authored Studio regions and framed exact T2 optics. The ordinary Studio GPU photo path does consume the native forward rows through `CausticPhotonMap`.

A separate Chrome Studio exposure was rejected by the local server with HTTP 403 before a render job began. The Studio tab reported that account assets require sign-in. The account gate was left intact.

## Analysis

The matched image evidence supports a missing camera-side merge of post-prism screen arrivals in the native T5 route. Porting the GPU shader directly would be unsafe without checking its density and amplitude conventions against the CPU connection estimator. The existing shader uses a VM denominator and merge area; the CPU connection code uses a VC balance weight and geometry term. The sign-in issue is independent of transport.

## Recommendations

Verify a CPU VM estimator against the existing GPU VCM on a controlled non-optical fixture, then apply the verified native merge to the full Studio fixture. Repeat the matched gobo photo comparison and submit an authenticated browser photo without changing the access policy.

## 2026-12-06 follow-up

Spectral head `59b7472` implements the CPU VCM merge on exact Studio T1–T4
paths. A live glass fixture exposed and repaired a GPU material-uniform
mismatch and a CPU delta-cut density omission. The new VCM gate and existing
connection parity gate pass; a full 128 px bench run records 27,183 positive
merge bands. Its displayed frame still has broad connection energy instead
of three clean spots, so the remaining work is to measure the merge-only
screen contribution and its relative scale against the GPU caustic photo.
The 403 browser account gate also remains open.

## Prompt History

- User: “engine_toy\\LIGHT_TABLE_CONTINUATION.md”
- User: “they are out of credits, I'd like you to take the work up”
- User: “make this continuation and all its reaches your goal”
- User: “oh for real are those lasers hitting a square prism and it is aimed going into there aperture or where is things going”

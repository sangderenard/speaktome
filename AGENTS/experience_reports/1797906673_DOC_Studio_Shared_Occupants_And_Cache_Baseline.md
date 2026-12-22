# Marble Studio shared occupants and cache baseline

**Date:** 1797906673 (2026-12-21 local)

## Overview

Native house state now persists the accepted heavens epoch, clouds and weather-card readings across canvas reopen. The local walker's actual feet and room join the same MapState register as NN actors and verified web playback actors. Native Avatar Projector slot resources and data-dish packet paths have also been authored. These changes are source-level continuation work and still require a newly laid house.

## Steps taken and receipts

- Nodus `a5a361a` preserves the first accepted environment epoch and game seconds in the existing Heavens settings. Clouds preserve their accepted sample time, cover and rain. Both readers accept version 1. The focused C++ `heavens_baseline_test` linked against the existing tensor library and passed, including reopening under a different wall-clock reading and moving the existing clock input backwards.
- Nodus `c22828d` connects the local Walk / Collide position to MapState. The existing bake walker remains independent, and accepted remote playback moves still update their own occupant slots. The native `house_use_test` passed this path and freeze rejection.
- Nodus `8b5a691` adjusts the web PanoramaViewer's existing focal control with wheel detents. Tested pixel and line delta normalization, focal limits, reversing direction and the accessible value, using the existing Turing projection and eye modules under Node.
- Nodus `3c842e9` extends the existing Avatar Projector with optional indexed body poses. Its MapState snapshot has its own native tensor handle. The projector emits existing WalkEdit pose records to the established walker edit input, keeps accepted work under backpressure, hides empty and banned slots, and gives each occupant its own pose. The same `house_use_test` passed native local and web map updates, independent projection, and a blocked output followed by delivery.
- Turing `61b3860c0` reserves authored body resources per MapState slot, sharing the resident human-form geometry ranges. The existing Resident body is retained. The local slot is identified explicitly. Unused slot bodies belong to the Avatar Projector resource catalogue and have no invented static world room. The map determines their rooms when occupied. A focused source-level authoring fixture passed. Nodus `13faafe` starts the reserved poses hidden. Combined lens/raster commit `c4d02a6` filters the local body from first-person color and all dynamic bodies from durable background color and shadow rendering. Full native raster/house verification is still pending.
- Nodus `875657b` sends a separate owned HouseMap snapshot through the existing FrameTensorPacket encoder into `data_map_state`. The payload is the existing F64 map-state layout, dtype 2, rank 1, color and origin zero, within `NFRM001\0` envelope. It also copies an existing native video-matrix feed 2 map image into `data_map_frame` as sRGB U8 RGBA FrameTensorPacket. The optional subscriber does not select a feed or request another GPU render. `house_use_test` and `video_routing_test` passed actual independent handles and exact map pixels with no extra render demand.

## Findings and next steps

The lay presently does not wire a running HouseClock into either Heavens clock input. This makes the current sky stationary after startup, but older canvas versions lose the wall-clock epoch when reopened. The persistence fix retains the accepted baseline. Existing `ClockSample{seconds,opportunity}` is the appropriate native input contract for an explicit rebase on ephemeris pin 0 and cloud pin 3. An explicit remote/head control and a cache generation baseline across fresh lays still need integration.

The video-matrix map image is native raster feed 2. It is composed from the actual map console overlay, crop, roster and authored base. The raster renders it when existing routing selects feed 2 and its state is dirty. The map packet stream observes those frames. An independent remote request must use the existing video routing and demand faculty. It must not change the desktop's selected view or initiate unconditional background map draws.

Archived panoramas presently contain only color frames and actual recorded eye/direction. There is no stored native static depth or per-take geometry keyframe reference. Correct dynamic web avatar composition needs that provenance and avatar-only native RGBA/depth rendering at the actual accepted occupant pose and matching exposure. The browser can compose delivered alpha/depth without relying on shaders. A position marker pasted over color alone would not respect wall occlusion. Native indexed bodies presently follow accepted feet using the authored stance, while the existing Resident's receipt carries yaw and eye level. Additional actor and playback orientation data remain to be published to the authoritative pose path.

All new graph connections and body resources must be verified in a fully laid native house before claiming deployed shared avatar rendering. No active house was restarted by this work.

## Prompt history

> I want to remind you to finish past work that's been overlooked, including a light at the back of the lab so I can read the machines

> also we used to have a little dot reticule that would turn blue on control surfaces and that doesn't seem to exist anymore, also we need to think about getting the bare basics of each view mode working so closely together that we can flip between modes in the shell and on the web

> you can dispatch agents to catch up on my demands I feel like a lot of stuff isn't being done

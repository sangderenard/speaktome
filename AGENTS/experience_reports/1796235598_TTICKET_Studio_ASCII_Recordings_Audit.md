# Studio ASCII recordings audit

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `df7f156fc57c49e99f5b03364fd760d2`

## Environment

Current Turing `origin/main` 398cf7d2 through a clean linked worktree. Existing MP4s were inspected with ffprobe; generated ASCII page and build script were read without rebuilding.

## Steps to Reproduce

Inspect `examples/meowdoku/ascii_motion_build/recordings/*.json` and their MP4s, `build_site.py`'s manifest loop, and generated `web/ascii-motion.html` source ids.

## Logs and Output

All four requested categories already exist and are included once in the generated selector. H.264/24 fps assets: default marble 236 frames at 1280×960, imported Stanford Bunny 138 at 1280×960, jade/ruby D20 106 at 480×456, and black-felt D20 120 at 480×456. Video commits `6db150b78` and `344cfa04d` date to 2026-11-29, before the later rigid-motion/camera changes. The existing `record_solids.mjs` drives the Studio capture path and checks per-frame lens samples, but these older MP4s are not a receipt for the later fixes.

## Attempted Fixes

No duplicate asset or selector entry was added. Ticket moved from open to investigating at version 2 with the current inventory and remaining capture gate.

## Current Status

After relevant motion and rendering fixes stabilize, refresh only the assets whose visuals or timing changed, using the existing recorder and actual Studio shader/lens; inspect browser playback. See `todo/studio_ascii_recordings_refresh.stub.md`.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done

> Before doing work, inspect present sources and omit deliverables already implemented and used successfully.

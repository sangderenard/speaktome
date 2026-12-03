# Radio levels native binary check

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `012542d112b64975a9f62b663aea5b2c`

## Environment

Windows local service configuration `srv/state/run/nodus_radio.json`; current Turing source in the clean `C:/temp/tb` worktree and reviewed Nodus source at `a4923ab`.

## Steps to Reproduce

Copy the original `upload:278:584614fab919f862f7d12159ef14896a` FLAC to `C:/temp/radio_levels_179623`. Decode it using `meowdoku.suno_radio_assets.run_codec(..., "flac_decode")` with scratch work roots. Pass the decoded WAV to `meowdoku.radio_upload_assets._analyze` using the configured native Radio executable.

## Logs and Output

The 27,482,133-byte FLAC decoded to a 45,765,292-byte WAV. Analysis immediately raised `ControlError("Nodus Radio analysis failed", 502)`. The configured `srv/tools/nodus-radio-20261119/nodus_radio.exe` exits 2 on the current analysis invocation and prints usage ending at `[band-scale=log|linear]`; it lacks the `[analysis-file]` argument accepted by current `nodus/tools/nodus_radio.cpp` and required for NRAD output. Building the current target in the existing Nodus build directory stopped at `LNK1104` because `build/Release/nodus_tensor_core.dll` could not be opened. No live asset, database, or Radio configuration changed.

## Attempted Fixes

No source or deployment change. The exact installed-binary mismatch and build lock are recorded in ticket version 9. A separate CMake build at `C:/temp/nodus-radio-build-1202`, configured with `NODUS_ENABLE_TORCH=OFF` and `NODUS_NO_DEPS=ON`, produced the reviewed `nodus_radio.exe` without overwriting the in-use DLL. A scratch copy of the Radio JSON pointed to this executable. Running Turing's existing `_analyze` on the decoded original Lantern WAV passed: 2,145,216 NRAD bytes, 44,692 continuous records at 48 kHz, from frame 256 through 11,441,152 (238.357 seconds), with nonzero RMS and bands. Ticket version 10 records this acceptance.

## Current Status

Both preexisting Lantern uploads still lack `levels.nrad`; the station is waiting and the jukebox is paused. The live configured executable remains old. A controlled install and live playback backfill, then browser meter and timing acceptance, remain open. See `todo/radio_levels_native_binary.stub.md`.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done

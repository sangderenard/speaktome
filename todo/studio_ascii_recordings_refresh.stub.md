# Refresh Studio ASCII recordings after fixes

SpeakToMe ticket `df7f156fc57c49e99f5b03364fd760d2` is investigating. The four requested source categories and selector entries already exist on Turing main. Their MP4s date to 2026-11-29, before the later rigid-motion and camera fixes. After those dependencies stabilize, use the existing `ascii_motion_build/record_solids.mjs` Studio recorder to refresh only affected assets, verify per-frame lens and simulation/render synchronization, and inspect browser playback. Do not create duplicate selector entries.

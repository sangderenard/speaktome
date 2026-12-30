# Eigen base math crossover

**Date** 2026-12-26

Nodus checkout `codex/eigen-base-math` started at `fd45c183`, which contains both the tuner and the display curve change. `34ca324a` caches the radio's Hann coefficients. The FFT input preparation at 4,096 samples took 19.218 µs before and 5.457 µs after, with matching windowed buffers and power at every ring position tested. The radio loopback acceptance run emitted zero packets on both the checkout base and the changed build. The Windows Release build and both CTest cases passed.

The [lane handoff](../../../engine_toy/bulletin/crossover-to-codex-2026-12-25/eigen-base-math.md) records the build paths, reduction comparison and blur trials.

## Prompt History

> Then start at section 6, entry 1 of the table; settle first how a row's
> build finds Eigen's headers. Task B waits for the owner's answer in section 7.

# User Experience Report

**Date/Version:** 1797970666 v1
**Title:** Marble Studio live transport: batching, WebSocket and graph policy port

## Overview
Continue the Studio handoff: remove the live-control backlog, make web sync as fast as possible, give the running house a graph policy port, deploy and profile.

## Prompts
- "we want the fastest possible sync, broadcast out and taken in as parallel and as fast as possible, to move principally the controls and the state deltas back and forth through the web connections in as professionally fast a way as we can"
- "what's the cabling problem with the new graph policy system"

## Steps Taken
1. Batched `tcp_byte_stream` and live controls in Walk / Collide.
2. Added the root hook port TCP row and `/api/live/ws`, with an Apache WebSocket rule.
3. Refreshed the saved house, restarted it and the gateway, measured latency, trialled Free mode.

## Observed Behaviour
- Control to camera went from 11.4 s to about 50 ms.
- Free mode stops tables that greedy mode runs with empty inputs.
- Test players leave bodies at the spawn; restarting without saving removes them.

## Lessons Learned
- Canvas port names refuse whitespace; a refused declaration shows up only as a failed cable.
- Public-route timing needs one thread per TLS socket.
- Do not conclude from a black frame; vary the view before blaming geometry or bodies.

## Next Steps
Details and open items: `engine_toy/bulletin/continuation-simple-2026-12-22.md`, section F.

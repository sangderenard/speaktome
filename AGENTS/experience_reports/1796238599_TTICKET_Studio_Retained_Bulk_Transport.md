# Studio retained payload transport audit

2026-12-02 UTC. Ticket `c6a46a4ec7344c1184fcd66f48ea3531`, version 4, remains investigating. No source edit or cross-host acceptance was made in this visit.

`nodus/include/nodus_link_settings.h::BulkMux` does move typed byte streams over `nodus::link::Link`, with a 256 MiB receive cap. Its `WorkItem` stream is decoded by `nodus/tools/link_volunteer/link_volunteer.cpp` into `nodus/include/nodus_link_jobs.h::WorkItem`, which holds a definition/card, tensor inputs and state writes, and output addresses. That is not a Studio request/result envelope or active loan association.

The actual Turing bridge in `turing/examples/meowdoku/federation_peer.py::PeerSocket` sends and receives exactly 72-byte contract frames. `turing/examples/meowdoku/server.py::_contract_socket` enforces that control-frame boundary. The Studio adapter has `StudioProductDispatcher.receive_request` and `StudioProductProducer.receive_result` for exact current OFFER/ROUTE bytes, but this audit found no cross-host caller delivering those bytes. Merely using a typed bulk kind would not join the envelope to the authenticated Studio loan or establish producer-controlled retention.

The acceptance still needs actual authenticated home/A1 transfer, delayed/repeated result identity, FIFO receipt, and exactly one authorized `PhotoJobs.start`. The ticket note now records the specific existing transport mismatch.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal
>
> be sure to mark tickets closed when they're done
>
> your ideas are bad

The user supplied `C:\dev\Powershell\AGENTS.md`, including its instruction to use existing systems and measure before claiming success.

## Next Steps

See `todo/studio_retained_bulk_transport.stub.md` for the remaining ticket acceptance.

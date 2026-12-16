# Machine Sim sync distributor board

The four-output distributor from `pcb_studio.bench()` was fabricated with
`FabBus` and the server spooler at outer base `9863b06`. The demo routes
the panel and radio contacts through `J_IO`. The initial layout passed the
router because those connections had been marked as handled before a pad
was assigned. The component reference above a part now moves below it when
the upper label would cross the board edge.

The finished 70 × 50 mm workpiece has eight soldered parts, 65 drilled
holes, 19 riveted vias and zero unrouted connections. The output directory
contains its Gerbers, drill and placement files, BOM, finished workpiece,
Machine graph, OBJ and Marble Studio Phong exposure.

`sync_rows.row_request` compiled the four-lane `sync_row` through Turing
`adc1e4cef`. Nodus `3a0bc33` adopted the Windows LLVM DLL as a tool in a
stateful machine table. Across 1,600 board ticks, all four output columns
matched the AbstractTensor reference byte for byte. The test drove a wired
camera edge and exercised the third lane's pre-flash and main flash.

Recreate the deliverables with `engine_toy/examples/recreate_sync_distributor.py`.
The generated `dist.machine-table.txt` references the program from the
output directory. The verified build lives in
`engine_toy/artifacts/finished-sync-distributor/`.

## Placed photo cabinet dimmer

The `dimmer-pack` now declares the existing `dimmer_row` on its main PCB.
The four faders, four mode selectors and four breaker reset buttons each
have a pin on that board. The generated 70 × 50 mm board routes all 12
contacts from `J_IO` to `U1` with zero opens. The reset region is on the
moving button mesh.

The LLVM row product was generated from `hot_light_rows.row_request`.
The Nodus table generated from the placed circuit ran 150 ticks. Its
voltage, current, firing angle and trip state agreed with the source row
to within 2.7e-12 relative error. The test moved every fader, exercised
the mode detents and reset each breaker individually after an overload.
Route and native receipts are in `repo-cache/studio-photo-dimmer-pcb/`.
SDL control dispatch, the power feed and the DMX address remain open.

## Signal cabinet rack manual

The manual on the clinical lab signal cabinet reads the rack's live Nodus
table modes. Apply dispatches the existing module execution-mode UI action
and reads the mode back from its canvas. SDL verification exercised all
four explicit modes and Inherit on the first generator while the second
generator kept its setting. Inspection uses the placed panel regions and
PCB connectors. The wired mains strip and ground bus are omitted from the
missing PCB plan findings.

For the disassembly work, Creature Studio already exports the Living Map
EntityInventory, Hotbar, PlacementPolicy and authored input contract. The
starter garage already names `tool.bit-driver` and the pegboard. A contract
check preserved the driver's entity through pickup and equip in slot 1,
and the placed tone-generator model specifies Phillips drives on its rack
mount and wrapper screws. The SDL pickup and fastener actions still need
to consume those records through Nodus.

## Prompt History

> recreate a finished circuit board with lowered program in the latest demo for machine sim

> can you set a goal to get all the machine controls working and on realpcb plans for their controls, sniff out all the rack machines and what they're missing

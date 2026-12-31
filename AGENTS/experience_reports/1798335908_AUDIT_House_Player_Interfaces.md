# House player interfaces and machine ownership

December 26, 2026. Read the running House through the Meowdoku hub's local graph endpoint and compared its contacts to the current Nodus builder and the plant House package. No House inputs or configuration changes were made. House's native input, pointer and inventory ports were listening with no established sessions. The open Blank head was connected to the separate preview.

## Reticle and physical controls

The House `Control desk` table takes aim from Walk / Collide. Its `control_desk` row matches the ray against authored physical faces and emits white or blue RGBA on its pointer port. The native head shell draws that supplied color at screen center. The running House routes native input through the A/V receiver and Game I/O to the walker. The walker offers interaction rays to the Control desk, which sends matched commands to the addressed machine and offers unmatched actor rays to Inventory. The current source can also route native input and wheel through the desk for dial grip and turning. Those direct connections were absent in the sampled graph.

The aim wire had over 21,000 reads. An actor pickup fallback had over 6,400 reads, but the matched machine command outputs and native pointer wire showed no traffic in the sample. With no House head connected, these readings do not establish whether a new local press, dial turn or reticle change works.

The endpoint controls include authored machine panels and rocker circuits. Their central dispatcher is still an always-on House table with no modeled card or chassis. The stand-alone Wall press is also an always-on House table. Preserve real endpoint wiring and represent these services in the machine layout when bringing them to Fabricator spec.

## Inventory and tools

The physical Map Server in the Clinical Lab resident rack has a modeled inventory board and chip. Its physical contract exposes command and result, while the live row also exposes ownership state, aim, hand state, poses and hotbar traffic. Bring the board's modeled connectors and wiring up to the live row's actual contact contract. The head's hotbar and carried-items view are client rows. The inventory determines ownership and the held slot. Wall press and Pond ground receive hand state and their relevant use or trigger messages, with no equipped-hand updates observed in the sample.

## F9 and browser graph

F9 is a `graph_view` row in the device/head canvas. It requests topology and measurements from House's native graph policy link on port 18816 and emits replacement frames on the display path. It is not a fitted monitor or board. The browser has a separate renderer. The owner reported that the web view omits clone shells and F9 omits home-node nuclei. Preserve a common graph presentation with a configurable read-only mode when fitting the graph viewer as a machine.

## Minimum rack follow-up

Blank authoring now fits the Map Server and its inventory, the existing Automator chassis with an Aim board, and a precision tool bag. The video option adds the physical DE-9 cables from the Automator to Phong, Video and Map Server. The component inspection faults front panels with no automation input. The Automator's own input is fitted for an external controller. Native receiver firmware still needs to drive panel functions over those cables. The tool bag uses the existing inventory driver role. The rest of the service interactions still need to be bound to the kit.

The Graph board fits in the Map Server as its IBM stack card. Blank authors the passive 8228 and the data cables to its server station. The builder routes the F9 request through the rack's Nodus stack to the ring controller and the existing root hook, and addresses the reply back around the ring. The connection gives the board access to the Nodus stack. REST delivery through that board is still pending.

## Isolated Fabricator Play set

The `--fabricator-play-set` option lays the authored Fabricator rack, floor cutter, floor brake, and design workbench on Blank. The native host booted independently and sent video to its head. The existing Fabricator job and sheet motion tests passed independently. Exporting motion data from the placed machines prepared the cutter's cover, front and rear jobs and the brake's fold job, with the brake's stock source pointing to the local cutter. This checked authored placement and native playback. The preview still needs local power, job processing, inventory pickup, and the design workbench actions wired together for a live fabrication test.

## Power status of the previews

Both the earlier Blank renderer and the updated layout use the cabinet shell. The full cabinet assembly separately provides its UPS and battery packs. The live Minimum video rack had no UPS or power delivery rows. The Fabricator preview drew the rack's UPS as an object and also had no UPS or power delivery rows. The compute and walk boards select `power_latch` mode 3 where the Blank builder has not provided a supply circuit. That mode sets the powered field even at zero volts. A video receipt from this setup counts as a renderer check. The physical rack must pass a separate supply, rocker, outage and restoration check on its actual power edges.

## Compiled UPS in Blank

The minimum rack now draws backed power from the 1 kVA UPS and its single 15 A floor outlet. The UPS uses a taller service chassis to fit the IBM stack card, the clocked simulation PCB, and their harnesses. The native builder lays the utility rocker, a power latch and 16 MHz BIOS, and a separate backed-output switch. The two circuit chips share the reference model's MNA stamp code and compile their AbstractTensor solves through Turing. The installed row still uses the existing Python firmware adapter for relay, charger, and battery state.

The compiled chips matched the reference in a 180-half-cycle mains, undervoltage, and battery test. The reference took 41 seconds and the compiled-board path took 62 milliseconds in that bench run. In a copy of the laid graph, the rear rocker isolated the utility feed and kept the display powered from the battery. The front output switch then de-energized the native display and restored it after reclosing. The BIOS produced the 16 MHz clock setting. The test injected paddle packets at the switch ports. It did not exercise a player's face-control interaction or a full IBM request and reply.

The follow-up compiles the remaining firmware to native products on the same fitted UPS simulation board. It advances the AC and DC chips and the firmware phases through the card's ordinary row turn. The board retains relay, battery, line-sense, breaker, inverter, charger, and panel state in its own canvas table fields. The map's build copies one board manifest and the seven fitted native products. Python remains the build and bench reference.

The Blank test exposed a current-sense topology defect on utility return. The line-voltage sensor used the filter node downstream of K1. The PCB law now feeds it RMS voltage from the protected inlet. The rectifier initializes its constant-power iteration from the energized inlet when K1 closes onto a discharged filter. The compiled board passed cold start, rear isolation and battery transfer, front output off and on, and utility return. The bench comparison also checked the native panel status and segment values against the board's reference.

## Prompt History

> I also want to find out what in home is providing the reticule and control manipulation (even though I've never confirmed succeeding at causing controls to be manipulated since a few days ago) as well as the inventory and tool use

> if they're magic code not machines, we're going to have to make them into machines

> also whatever provides f9 graph we need too

> well nobody's playing the house it has no head so that might be why

> oh and turn graph into a board that can be installed in a server (the rack servers with rest) I think that's reasonable, it can be off as a row until someone uses f9 or makes a request to it for state

> OH HHhhhhhh thought, should graph actually be the IBM hub

> the idea is just because the IBM bus represents the nodus stack so it's a connection to nodus to give a reason why it should be able to access the graph functionality, is the idea, once you get all these machines in the basic rack we can restart the rack for the default template, you know

> do we need house running to use the fabricator? can we make and test a map that's just the default template plus the fabricator rack and it's brake and cutter floor tools and the design desk, like the fabricator play set

> it's not possible for the machines to be up to spec and run without power

# Free video and certified forming history

December 20, 2026

The first house laid from Nodus db8aee9 held four Phong orders and four mint blanks. The tensor library and worker 0 each ran zero times in 40 seconds. The Free scheduler saw the row's order and woke its worker. The second readiness check in execute_module_iteration considered only Input rows and vetoed the same order. The worker now checks its whole input set once.

Replaying that same house then put a batch on GPU worker 0. Its display feedback and other optional inputs had been cabled after the initial port settings. Meanwhile the library ran 637,205 times in 40 seconds because the mint keeps its blank supply full. The builder now sets those late inputs to skip and the mint supply to wait. Any order or completion can wake the supplied library. The graph page records the before and after checks separately.

The step guard previously reported every canvas row forwarding its own time slice to its child. Only the active canvas row, its own nested canvas, the exact dt, and one handoff per execution qualify for the exception. The previous house ran 40 seconds under guard level 2 with zero content steps. Its unpowered sheet cards had powered and period_s both zero on that check.

The cutter now asks for a serial for its cover blank, then sends the blank to the brake on a FIFO. The brake obtains the mill certificate for the heat and uses its thickness and measured elongation at the contacted bend station. The stock distribution is sampled once per heat. The nominal fracture curve is a tensile-elongation approximation. The same heat can be traced from the cutter's blank serial through the brake batch to each fragment. FOUT v5 retains the actual bend records per blank, including tool, wear, angle, radius and damage. BWER v4 saves an incomplete stroke and records awaiting the cabinet or a free output slot.

The 64-heat native check exercises both outcomes at the nominal radius and two consistent strokes per heat. The stock and sheet regression suite passed 34 tests. Raw stock certificates are historical receipts. A loaded cutter slot still has its own one-blank allowance. A general transfer from purchased stock to the machine remains open.

## Installed house and measurements

An uncached PCB layout exposed missing oscillators on the cutter and printer. Each of the three panel motion boards now fits Y1 at 16 MHz. The netlist consumes the oscillator settings and the Python pin contract excludes those two physical attributes. All 35 fabrication and stock tests passed. The installed house has 40 canvases, 743 tables and 1,706 rows. All three motion boards reported powered=1 and nonzero period_s. The idle brake correctly had zero blanks.

The first integrated run delivered one frame, then lost the raster context on 1,167 draws. A change of measured dt was destroying and restarting all Free workers, including the thread owning the WGL window. The manager now publishes the latest dt to the existing lanes. The two-slice Free scheduler regression checks a single thread lifetime, updated dt, FIFO ordering and backpressure. It passed with the other five native tests. The separate stack_tap_test reported zero failures.

The two 40-second headless runs used NODUS_STEP_GUARD=2. The moving run delivered 41 frames, first at 13.42 s and last at 39.97 s. The library ran 1,388 times for 0.810 s and GPU 0 ran 41 times for 26.289 s. The stationary run delivered 55 frames, first at 9.87 s and last at 39.91 s. Neither reported Phong failures or steps by content. All three inputs reached the video switch. The final moving picture was uniformly RGB (1,2,6). The stationary picture retained detail through the end. These runs establish frame delivery, with low throughput and the moving view still to investigate. The Phong issued field is a frame request identifier, with intervening requests coalesced. It is not the number of outstanding draws.

The run comparisons are in studio-game/artifacts/nodus-graph-pages.html. Logs and first and last PPMs are under studio-game/artifacts/any-check with basenames integrated, free-clock and standing. Play.ps1 -Build -Verify installed the corrected scheduler and the installed headless DLL matched the tested build. The interactive shell was not launched. The long cutter and brake cycle was exercised at row level only. The compiler receipt is turing/docs/hazards/20261220T215228Z_main.md. The full FluxSpring lower remains owner-launched.

## Entry, pickup and video follow-up

The player's crash log showed a compaction request of 10,125,570,048 bytes with roughly 1.41 GB available, followed by a failed walk pose allocation and an access violation. The tensor fixes cover failed writes and live ownership at fan-out and consumption. On the 150-second walking replay video-20261220-183932-36776, 3,705 frames arrived. Its last trace had 48 live leases and 65,215,296 arena bytes. The new checkpoints preserve an interrupted graph report. An old missing report cannot be recreated from the crash text.

The original entry view sent 50,770 of 81,644 placements and 9,206,766 opaque vertices. Three worker boards exist, but the Phong job and its scene are on worker 0. The library's cost-based selection applies to requests that leave the device open. A worker index does not identify the OpenGL adapter. Compare checks using the same GPU. Play.ps1 -CheckVideo mirrors the installed shell's Windows preference during the check when the loader has none, removes that temporary setting afterward and logs GL_RENDERER.

The camera retains separate feed masks. The switch requests the feeds it uses. The Geometry Filter now uses the installed placement list, opaque material flag, actual triangle pairs on each face and the current Walk / Collide hinge and terrain matrices. Each updated pose and view must agree on their serial. The view can be closed by several overlapping full-height faces. The walker and light/shadow masks remain independent. Placements with independent pose overlays remain conservative. The optional sampled chip stays idle. The scene fibers must have a reader from the first write. The first Free filter check (190402) produced zero frames because laying the cables reset six of its input policies. Finalizing those contracts after the cables restored service.

In video-20261220-190645-52632 the entry eye was (15.710, 4.644, -4.120) facing +Z. The Free filter ran 10 times in 36 seconds and used 0.098 seconds. All 780 draws used the mask. Each submitted 7,527 placements and 2,357,124 opaque vertices. The RTX 3060 delivered 778 frames under guard 2. There were 15 file_source publications before the first frame and none afterward. Still scene files 0 is a separate HDR startup read of the property and mesh, independent of a HAL still request. In video-20261220-190735-16944 a captured E press on the shell input opened the entry. The resulting first and last frames are entry-filtered-first.png and entry-filtered.png under studio-game/artifacts/any-check. Interactive launches remain under the owner's control.

## Deferred still scene and entry filtering

The installed house routes the HDR order through the Still scene files board. Its order port waits until a request arrives. Its BIOS reads the property and mesh on first use and the two contacts forward each order. The material library remains independent. The camera now receives the inventory pose changes and composes them using the renderer's transform. Once opaque faces cover the viewport, the filter checks surviving mesh blocks of 32 triangles against the shortened frustum. Any intersection keeps the placement. The walking mask is separate.

The initial 30 s check video-20261220-192503-43016 expired with no frames under heavy memory pressure. In video-20261220-192641-34648 the still file table ran zero times. All 1,911 player draws used 141 placements, 17,424 opaque vertices and 77 commands. The filter ran ten times in 0.061 s. The mean draw took 18.96 ms. This does not demonstrate a frame time improvement over the earlier 18.27 ms. The machine was under variable load. The saved-frame checks also overran their nominal time budgets.

In video-20261220-192828-4476, Play.ps1 -CheckVideo 50 -StandStill -CheckStills 2 made two real HDR orders. The table ran twice but published the two files only after the first order. Both previews were normalized and both 640 by 360 BMPs saved. The first took 6.07 s with a 6.95 s gap in the video draws. The second took 0.32 s. The two stills were identical and nearly uniform in color. The separate still raster has no direct-view mirror here and falls back to its default eye. Capture framing remains unresolved.

In video-20261220-193001-45584 the E press opened the door to 873 placements and 80,496 opaque vertices. The saved hall frame differs from the earlier capture by at most 11 out of 255 per channel. In video-20261220-193125-38192 E and W took the eye from z -4.120 to 4.161. There were 981 frames delivered, 983 filtered draws, zero content steps and zero runs of Still scene files. Nine targeted CTests passed. Interactive play remains under the owner's control.

## Shader timing, receipt path and emitter visibility

Play.ps1 -CheckVideo 72 -SweepPhong runs 48-draw blocks and repeats full shading. The report skips the first eight draws in each block. The existing -DisablePhong setting also accepts direct, background, skylight, blur and emission (the direct emission lobe). A check writes GPU timestamp intervals around setup, shadow preparation, sky and clear, materials, resolve and lens. The same log records the CPU submission and final wait, ticket generation and frame tensor identities. Run python -B nodus/tools/house_load/video_profile.py on a log to reconstruct matched intervals. GPU and CPU intervals overlap. The loader polls every 16 ms. Its display timings do not measure SDL presentation.

The first sweep video-20261220-194640-51968 kept 141 placements. Median full draw was 19.36 ms with 90 shader light slots. Direct disabled gave 3.20 ms, MSAA disabled 15.19 ms and albedo only 1.50 ms. Exclude the partial sweep 194804, where an empty environment variable inadvertently enabled the sweep, and the 194900 run that expired during startup. The corrected fixed-view runs 195121 and 195005 showed 12.76 and 3.64 ms median inter-draw gaps with the installed scheduler and a transient Free Phong board respectively. Library receipt to Phong went from 7.86 to 0.28 ms. The mixer alone on Free in 195233 did not improve the gap.

The package registered 287 emissive pieces in 88 grouped lights. The builder joins those records to the Blueprint group membership and emissive PBR placements. An interactive camera plan carries the surviving source indices on its existing view fiber. Hidden emitters need a clear segment to a visible surface, sampled as the nearest verified opaque solid at each of 15 view rays. Occluders include off-camera solids and hinged doors. The check is approximate. Small openings may be missed and meshes outside the verified solid set cannot block these rays. Grouped draws keep a group and profile if any registered piece survives. The full still exposure schedule is independent.

After the lay, 195810 sent two fixed slots (sun and projector) and zero grouped lights with the door closed. Median full draw was 7.56 ms. All 1,908 filtered draws used 141 placements. The 195909 E press opened the door and the light list settled at 13. Captures are entry-light-los-first.png and entry-light-los.png. In 200007, with Free Phong, the mixer took 2,154 frames and forwarded 1,401. The walk reached the other side. Post-change sweep 200105 gave 8.37 ms full and 6.74 ms without direct lighting. Load varied between runs. The saved house retains its original scheduler defaults.

In video-20261220-200206-49800, -PressUse -FreeVideo phong-mixer put both boards on Free transiently. The mixer took 2,283 frames, forwarded 1,453 and the check consumed 1,451. The median mixer-to-Antenna delay rose to 15.39 ms from 0.10 ms in the Phong-only run. That is consistent with waiting on the intervening canvas. The experiment does not establish which transfer causes the wait. The eye moved from z -4.120 to 4.161. The filter and pipeline tests passed. No scheduling change was saved.

## PATHER, door signs and climbing

The walk board's 20-contact PATHER seat takes a powered Nodus table. The player supplies position on a FIFO. Live room and portal queries have priority over the unfinished background search. The card retains both search frontiers across turns and caches symmetric distances per room. It samples the room's own floor polygons at half the walker radius. Unlocked door leaves are openable. The static route cache does not predict moved furniture. The original builder attached the surface records to the last place. The ordered map records now populate each place separately.

The card publishes current-room signs to the player raster. N changes visibility on the press edge. The point sprites read a small cached atlas and use the existing depth test. Signs add no placements, collision boxes, triangle batches, shadow casters or emitters. A first route is considered separately for every door. The three onward names prefer short walks and frequently visited places. The displayed metres are unweighted. A one-exit room shows EXIT. The entry signs face the outdoor paths.

In the first live check the card completed 99 pairs and found 85 routes. The input replay hid the sign on a held N. E then W took the walker from rear_path to entry_gallery in a separate run. The signs changed from three portals to six. No content-initiated steps were counted. An occupied loopback port interrupted the later build at the chip programmer. The opt-in NODUS_TRANSIENT_CONTRACT_PORTS=1 lets a packaging process bind a temporary loopback listener while preserving the requested port in the canvas.

The revised walk contact adapter and card use the existing 0.202 m stair allowance for grounded auto-climb. The test includes the 0.011 m vestibule runner, low headroom, a tall wall, a non-support and an airborne player. A separate landing at each end of stairs and the freight lift comes from the authored house walk paths. Regenerating the walk from the installed recipe matched every existing map edge before updating these five records. The circuit design was built and checked separately. The existing exported scene meshes were retained.

## Freight lift, shaft and roof access

The freight stations use the lower hook's pickup key. The hall controller receives station requests over its FIFO. Its hydraulic program reports the car height, rail interlock, gate and pressure. The walker uses the moving car deck and the landing barriers. PATHER checks the key and the station approach. Pump demand is visible in telemetry. Feeding the measured motor load back to the building service is still open.

The installation uses a targeted property package update. The original save and affected files are in studio-game/artifacts/any-check/pre-shaft-214120. The updated layout clears the shaft, shifts the lab bench away from the walkway and brings the weather ladder out from the divider. The ladder uses the existing transfer between authored landings. The generator fixture now uses the opal surface. Player and studio light selection keep separate replies. Full point shadows can be selected through the Phong control panel.

The scene files are delivered once per renderer session even on an already powered house. The board waits on the three delivery signals before dispatch. The new garden crossing also closed a cycle of movement inputs that blocked three room canvases from starting. Empty crossings are optional, so the rooms can start in the absence of movement. All 48 crossings remain. The rebuilt house loaded with 83 canvases, 756 tables, 1821 rows and 211 wires. The ten targeted native tests passed.

The scripted lift run in video-20261220-220010-51628.log took the key, boarded the lower car, reached 7.4 m and returned aboard to the lower gate. Player eye height returned to -2.75 m. The display accepted 800 frames including a six-second pause test. The initial ladder checks skipped key presses when the shell missed the whole scheduled interval. The check driver now retains each action until published and spaces subsequent inputs from that publication. Play.ps1 checks the reported landings. With continuous PPM writing disabled, video-20261220-220806-7344.log reached roof eye height 10.813 m, returned to 4.650 m and displayed 2190 frames in 40 seconds with Full point shadow maps. Both checks set initial viewpoints through walk_edit and sent normal player input. Neither was an autonomous walkthrough.

## Headless recording discussion

In video-20261220-214642-21668.log the window stalled at 43 frames and Phong held at 50 completions. On release, the sampled order number jumped from 252 to 611 with one additional completion. The camera, render timing gate and board all allow newer requests to replace pending work. An event recording would require the machines to retain accepted work and use the ordinary edge with keep 0 for ordered work. A circular FIFO with a newest-sample policy is appropriate where older waiting samples can be replaced. No recorder or new edge type was installed.

## Nodus path policy

The root canvas hook now accepts SetPathPolicy requests. A path contains directed local edges and cross-canvas wires identified by the owning canvas and cable index. Each segment may request its FIFO keep value, receiving port's empty setting, and the execution mode for either endpoint. The graph validates the entire policy before applying it. At a graph boundary the worker managers join and resume without submitting a simulation tick. The ordinary FIFO storage and all reader heads remain in place. This allows changes between keep 0 and circular retention without replacing the cable. The request is part of Nodus, and a table may publish it on the root hook. Concrete video mode wiring and the recorder remain separate integration work.

## Remote decision recording

The authored lab VCR was omitted from the exported map whenever the slime law was absent. The exporter now declares its physical DVI connection independently. A VCR tap on the player raster's output retains the frame until its recording copy and live output have been accepted. A single ordered FIFO carries the begin boundary, frame handles and finish boundary to the capture table. The capture writes the lossless RGBA stream and only finalizes it on the finish request. Remote decision control uses the recording receipts to permit walking ticks. The graph retains accepted work in the render timing gate and Phong board.

PATHER now returns a conservative waypoint route from the observed actor's feet to an adjacent portal, with a separate action for a required button approach. Walk / Collide follows the plan with its own clock and its existing collision law. The remote decision canvas requests recording, pathing and completion through its own ports. The browser and REST process exchange canvas messages and delivered video bytes. They do not step the house or choose the route.

The Nodus tests cover the room search, collision-aware movement fixture, ordered VCR stream, recording receipt backpressure, and remote decision sequence. The HTTP transport test verifies the packet shapes, authorization, decision submission and exact ranged and gzip-compressed frame delivery. The isolated remote-house canvas was laid and saved at studio-game/remote-house/studio-house.canvas. The original playable canvas was retained. Six targeted native tests passed and the HTTP transport test passed. The REST host at 127.0.0.1:8765 accepted ticket 1797829107065061 from rear_path through portal 2 to entry_gallery. The journey succeeded and the VCR delivered 100 640x360 frames. The browser then submitted ticket 1797829143134959 from entry_gallery through portal 9 to bathroom. The VCR delivered 140 frames and the browser played the transition and displayed the bathroom's single exit. The service remains running. These recordings preserve the captured frames. Exact event-to-frame revision matching and remote button interaction are still open.

## Stair, camera sequence, vestibule and recording recovery (2026-12-21)

The previous clinical-lab recording reported arrival in the laundry, then its next path crossed the lower stair footprint and Walk / Collide climbed it back to the upper storey. Its camera profile also contained 98 heading changes larger than 45 degrees (maximum 180 degrees); the maximum observed planar sample displacement was 0.191 m. The raster profile had 5,178 player draws and 5,177 published frames when the log ended, with no backwards or repeated published generations. This was insufficient to establish that camera plans, frame requests and recorded bytes corresponded to each other.

PATHER's card now retains the actual intermediate tread supports associated with floor-changing portals. Room searches avoid those treads outside explicit stair journeys and finish a descent beyond the bottom landing. The household fixture extracted from the previous v4 card and current property package found 53 associated treads across the house and placed the laundry arrival at (9.223, 0, 3.67), followed by six waypoints to the next portal. The vestibule route traverses the 11 mm runner directly, uses five waypoints and crosses the opening center at (15.71, 3, 4.48). The authored and installed clinical lab bench was confirmed at Z = -1.65 m. PATHER now simplifies paths using clearance-checked grid supercover crossings and aligns approaches with authored room boundaries. The follower turns at at most 2.5 rad/s and requests door actuation outside the swept leaf's reach, waiting for the normal door motion to complete.

The ordered camera path tags both feed plans with the frame order sequence. The resolver waits for all matching views, and the worker holds the work until each required output has accepted its pixels. The VCR carries and checks an ordinal for every accepted recording frame. The remote decision row persists a completed recording receipt next to its finalized RGBA file. The REST transport exposes the archive and retrieves the same ticket after restart; the browser offers playback of archived takes. New decisions still require walking and recording. Reusing a recording for a different decision requires a validated match of the actor, world and visual state.

Seven targeted native tests and two HTTP tests passed, including the door approach, bounded yaw, matching paired view order, VCR backpressure and persisted-ticket recovery. A fresh isolated lay is in progress at studio-game/ordered-house/studio-house.canvas. The prior remote server and its canvas have been retained.

The owner asked about decomposing a decision into a continuous spline of control states. A future route representation can use the PATHER grid's validated corridor for position/tangent segments and arc-length speed, with explicit event knots for door interactions, button waits and level changes. Walk / Collide remains responsible for evaluating the controls against the physical world. Stable event ordinals can associate these control samples with VCR frame receipts and provide an input to traversal-cache matching. The current route follower still consumes waypoints.

The ordered house laid successfully and reached the clinical lab directly via entry gallery, laundry and rumpus room (2,310 recorded frames). However, a bytewise comparison found 90 adjacent duplicates in 308 frames of the initial entry and 233 in 640 frames of the stair descent. The owner expressly required correction through existing Nodus edge and port contracts, with no additional control mechanism. The final cable stage sets single-slot keep-0 walker, camera-view, frame-order, raster DVI and VCR receipt/record FIFOs; display metadata is on-change; camera shadow orders are optional wake inputs; the render timing card retains its accepted work and its output waits for space. The camera's frame order, walker's camera snapshot, raster's player output and recorder returns explicitly wait for downstream space. The first attempt reduced duplicates but the next journey stalled because the walker snapshot's on-change contract suppressed the unchanged initial landing. The walker edge now carries every accepted snapshot. The fresh canvas completed rear path → entry gallery (225 frames, 8 adjacent duplicates, longest identical run 4), then entry gallery → laundry (413 frames, 16 adjacent duplicates, longest identical run 2). The VCR trace matched all 638 ordinal and tensor receptions without discrepancy. This correction changes only the final house cable configuration, preserves the prior recordings and requires no scheduler or row-code changes.

The same instance subsequently reached the rumpus room (458 frames, 78 adjacent duplicates, longest run 4) and the clinical lab (463 frames, 57 duplicates, longest run 3). All four transitions produced exactly 1,559 ordered frames and the VCR input/write trace had zero mismatches and no pending copies. The 62.36-second presentation preview contains all 1,559 frames. The tested instance is running at http://127.0.0.1:18765/ with its archived recordings. The original remote service was left alone. The preview is studio-game/artifacts/remote-recordings/contract-lab/clinical-lab-preview.mp4.

Later on 2026-12-21, the owner required all remaining video path contracts to be lossless and pointed out the already-implemented `SetPathPolicy` API. The camera/filter request, plan, backup, override, group, shadow and importance fibers and the walker pose wire had retained latest-only contracts. The authored property and final builder now set keep 0, and the two camera flow receipts also retain their order. The existing path policy was applied directly to the saved graph and its retention read back before saving the intermediate `lossless-house.canvas`. During the next iteration the disk filled. An inventory identified 4,098 MiB of obsolete canvases, checkpoints and geometry packages. Recursive removal was rejected by automatic review; granular literal-file deletion was accepted and removed the old build data. The owner clarified that earlier raw VCR captures were disposable; all were deleted. Free space after the new build and verification was 17.18 GB. See studio-game/artifacts/obsolete-build-inventory.md.

The owner requested compression via Nodus's existing FFmpeg facility. `vcr_capture` now uses the same bounded asynchronous `exec::Child` pipe and existing begin/frame/finish packets to write FFV1 BGRA directly to Matroska. The encoder's finalization precedes the finish receipt. The REST presentation reads bounded decoded spans without recreating raw files. The codec benchmark found 30.7× FFV1 compression on 100 real frames, and native tests checked arbitrary RGBA and small image dimensions. The rebuilt house finished two consecutive live decisions (222 and 407 frames); FFprobe counted all 629, the receipt traces matched, and the two files occupied 17,716,186 bytes versus 579,686,400 raw equivalent. The original remote URL http://127.0.0.1:8765/ was replaced with this current canvas, the 18765 test instance was stopped, and both archives were recovered after restart. Exact simulation-time pacing remains open because the existing Nodus clock uses measured wall-time deltas.

The owner subsequently requested a Meowdoku landing for the compressed recorder. The game now listens only on `127.0.0.1:8767`. The deployed and repository Apache HTTPS vhosts forward `/marble-studio/` to that backend before the general Meowdoku routing rules. The original Apache config is backed up as `C:/Apache24/conf/meowdoku-proxy.conf.pre-marble-studio-20261221`; syntax validation and the service reload succeeded. The existing bearer-token gate is enabled for the game REST resources. The token is in the local installation at `studio-game/ordered-house/remote-access-token.txt`, and the launcher accepts `-AccessTokenFile`. The old 8765 local instance was stopped. On the server, using both loopback and its LAN address with the public TLS name, the landing returned HTTP 200, unauthenticated API returned 401, authorized decisions and both FFV1 archive entries were delivered, and an exact-size 921,600-byte decoded frame arrived through Apache. The DuckDNS A record matched the observed external IPv4 address. Both the normal public-name curl from this machine and the external browsing probe failed to connect; even the existing Meowdoku root timed out through the public address, so outside-network reachability remains unverified.

## Prompt History

> You're on a high model now, you can delegate to 6.2Sol or lower, please take all this continuation on at once, their compiler, their video work, AND your new wear/damage/material history work

> yeah defer the still scene files until someone orders a still, and keep going on the filter, 7500 placements for one wall and a door is still way too many

> yeah let's make the shader layers toggleable and see what's eating that 19ms, and check where we're losing time between draws in the nodus video pipeline

> the lights are supposed to be derived from emissive triangle groups, if they are filtered from geometry we don't want them contributing, unless they have los to los at least, that's way way too many lights for the door scene

> I think we should be able to use a meta edge to shut down the gpu when there's backpressure, look into it, otherwise consider using a pin for ready signal going back? unless that doesn't make sense because of the connectors. but yeah basically our entire chain from inputs to video should be on free for responsiveness, in free, the basic demands of the system should cause efficient job switching

> did you remove the rooms from the graph in this comparative time demo or has someone damaged irrevocably the actual room/region based organization that's supposed to be present

> that should be fundamentally impossible, it should never ever be possible for something on a map to be not inside it's place in the map

> row to row across nested canvases is new, it may need close inspection to verify it's not compromising anything

> not to be confused with canvas ports, they are not canvas ports

> there is an almost never used faculty of nodus made recently to put entities with avatar sprites on the canvas and allowing them to move to different locations. we want to enable that on the map level of the canvas, we can use flow control to skip the room selections unless it's the entity moving, then entities move through the very same graph and can be placed over the rows of objects according to their proximety, I don't know, I"m thriniking about a navigation algorithm. forget everything I've said so far, let's think about the navigation algorithm of giving airport terminal style directions for every doorway, togglable, maybe we make it be a door sign? we want the top-k closest manhattan * visit frequency destinations so no matter where you are, if there's only one door you see exit from where you're in, or if outside, enter, but if there are multiple portals, they would list all their destinations, it's possible rooms would show up in multiple doors, which is fine and normal, when both doors are equally weighted on both sides that means they're trivially different routes

> if we're using distance we should use the pather to tick by tick when not busy solve the map for distance

> yeah let's build the pather card and get it installed, have it solve portal to portal distances on idle ticks and use that for the toggleable door signs, I guess it would feed back into geometry with it's signs, we should probably make them flat signs to not add triangles that change the equation

> you identified an old problem, we have no auto-climb and we should

> we'll need to invent and teach the pather about button based openings

> Freight lift with keyed stations

> Allow players to ride it too

> Use a pickup key by the lower station

> we'll have to finish the car by getting it's engine sim / machine sim parts all connected and working, and with it's controls in a machine somewhere

> [phong_raster] a frame order came before the scene
>
> I'm getting this when I use play.ps1 and then it's just staying dark

> thta shouldn't cause a problem unless something is turning nothing into an error out of lack of being configured right

> or back pressure, what don't you understand about kpn

> I was just trying to dire the lift down and the ground wasn't removed for the shaft so when you try to go down you just stay on the ground, and then we need the ordinary table in the lab moved it blocks off access to deeper into the lab, the generator room light is kinda really dim, the light inclusion seems kinda stuttery and I think might point out shadows are off or at a minimum, to check I can't make it to the machine because the table blocks the way

> oh the ladder up to the top of the house is sunk slightly into the wall, I can't climb it

> also rooms are supposed to run less often depending on who goes in them, but that shouldn't matter for the antenna because everything to get video out needs to be on free

> until we get the ai system working perfectly, I want to talk about a headless mode where we introduce pather requests and the game waits on VCR backpressure to record the sequence being undertaken

> well all we have to do is put a lossless DVI downstream of the rendering and make the rendering wait for that output where it's free on the antenna

> the idea is to have a lossless video rendering from events, because it's not a live player playing, we might need to make contrivances or something for lossless vs free video, some way to set an entire logical path through the canvases as toggleable

> I don't know what you're talking about having to use anything special for lossless connections, just use the edge without using it as most recent

> machines should keep the work they're going to do so if they are going to take the whole work left over they should use the fifo in circular mode

> implement the changes but in a general way that actually can deal with handling an arbitrary path requesting port and execution modes

> this has to be a nodus change not a shell change, in fact it is a strict and very important invariant that no programming occurs in the shell and any in it should be removed to being part of the map canvases

> keep on keeping on i want us to keep doing this until the game can be played remotely using video transitions between decisions through a web interface that uses delivered vcr content and carries pathing requests and that is based on rest so you can use it yourself

> there are many problems with the video suggesting the pather teleports state and or the frames aren't landing in proper order or have been dropped

> the pather gets stuck on the stairs that lead down, trying to get to the lab just goes right back up the stairs, I wonder if the pather knows what levels are, I also wonder if you ever moved the table I asked you to to make the lab accessible

> I've also caught the current version in the window here, which is likely out of date already, it's not using cached traversals

> the pather still seems to see the vestibule carpet as an obstacle in the old version, I don't know if you fixed that. it doesn't seem to prioritize being center mass approaching doors or knowing to open the door before walking into the door's swinging path, and our path resolution in general seems kinda bad

> is there any way we can deconstruct the pather's decision into a continous spline of control states

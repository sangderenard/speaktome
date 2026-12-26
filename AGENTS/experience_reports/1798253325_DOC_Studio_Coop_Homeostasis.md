# Studio coop and homeostatic flock

**Date** 2026-12-25 local

The west side of the private garden has an optional yellow timber coop with white trim, a tar-and-gravel roof, a covered run, a hopper spreader, a waterer and the house learning carrier. `studio_property.py --chicken-coop` seats the default four hens. `--chicken-count N` changes the batch and hen meshes. `--chicken-free-roam` lays the yard gate open and reserves a bounded forage area beyond it.

The default carrier batch holds four hens, twelve plants, sixteen insects and twelve decomposers. Every organism uses the same nonlinear carrier. Its sensory connections and enabled hidden neurons are individual. An offspring inherits a mutated connection or neuron mask only when a nearby viable parent transfers enough stock to seat it. Native forward, reverse, MSE loss and Adam products are certified by the existing house assembly path. The live controller uses stock-based inheritance and selection. The separate carrier product retains its Adam training sockets.

Targets are based on spatially located sources. Movement changes later contacts. Requests for the same source share its actual available stock. Nutrients move between soil, plants, insects, hens, waste and decomposers. Grain moves from the spreader hopper into the yard parcels before hens can eat it. The existing Turing dt system advances all registered columns once per requested controller window and owns rollback. The Nodus board publishes observations and receives carrier predictions on its own ticks. It sends hen transforms to Walk / Collide on that machine's existing edit port.

Seven focused tests cover contact-dependent feeding, motion on the dt law, stock conservation, cleanliness affecting wellness, inheritance on transfer, multiple batch sizes and the gate. The 44-lane native carrier completed its certification path. Eight simulated seconds through its actual native forward entry and 80 managed dt windows moved the hens between 0.44 and 1.48 m. The modeled nutrient stock changed by approximately 2.1 × 10⁻¹⁴ kg. The Studio property export accepted the coop and the isolated package check assigned 96 mesh members to four hen poses. The operating house and continuation branches were left in place.

The full property package and isolated `studio-game/artifacts/chicken-coop/chicken-coop.canvas` laid successfully. The flock pose cable is attached when the walker is laid. The preview helper expected the legacy `shell.input` port. Loading the canvas and advancing its ordinary native clock instead verified live foraging state, soiling, hopper use and moving hen poses with zero graph steps initiated by content. `farmhouse-coop.png` in the same folder is the Studio Phong preview.

## Collapse and recovery

The closed-boundary run measured 2.58 kg from soil to plants and 3.94 kg from waste back to soil in its first 600 simulated seconds. It observed 71 births with a modified mask, all with generation-one ancestry in the sampled pedigree. The four groups all died out by 840 seconds in a 900-second replay.

The experiment now admits outsiders after five seconds below one quarter of a species' starting population. A spare lane receives tissue carried in from outside, a fresh seeded topology, and a new location. Resident genomes change through their own reproduction. The four boundary lanes keep a cumulative ledger of imports and the vacancy clocks in the managed dt state. In the 900-second comparison before adding weather and cleaning, the open boundary ended with one hen, three plants, three insects and three decomposers after 133 arrivals. The ledger accounted for the 6.34 kg of imported biomass.

The worker is scheduled every 120 simulated seconds. The seeded appointment models 80% attendance, 75% punctuality among arrivals, and 80% odds of a good job. The exported stock includes litter from the coop and pen and decomposer tissue located on dirty cells there. A missed or partial job leaves the cleaning-due field set. The weather input uses the Heavens ephemeris' environment reading, with outdoor temperature approximated from solar elevation and rain. Those signals change foraging, shelter seeking, sleep and intake. The removal ledger permits a stock-balance check across both the immigration and cleaning boundaries. With 300-second test days and recurring rain, the 900-second run ended with one hen, three plants, three insects and three decomposers. It imported 6.125 kg and exported 8.688 kg in muck. The peak stock-balance error was 1.78e-13 kg. Replaying the same weather and worker schedule with arrivals disabled left all four groups extinct at the 300-second sample and thereafter.

The full fixture passed ten tests. The first public report exposed an unconnected hen-pose output that stalled the controller's send cursor. The walker builder now connects that port to its existing edit FIFO. The standalone host takes environment clock samples through the existing data-dish port. The Heavens' existing port splitter gives the coop and data dish their own copies of the same reading. The public graph verified nine weather samples, 33 batched predictions and 132 hen pose updates at tick 201 of the rebuilt host.

The first public test incorrectly used the House peer label. The coop was disconnected from House and relaunched with a dedicated `coop` sharing link. The public report stopped showing the coop under House. The Meowdoku configuration now specifies `Chicken coop` as a separate peer alongside House, pending deployment. An isolated native relay reported both titles simultaneously on separate links. The existing A and B graph menus now list the titles of all live feeds in the current report, and held readings retain their feed title. A browser check exercised 45 supplied feeds, independent selection, feed reordering, holding a reading and a disappearing feed. This tests the menus beyond the native report's current 32-peer limit.

## Standalone coop

The owner directed that the house stay off and that only the coop canvas and its required data be opened. The whole-property test process and its relay were stopped. A read of the saved property located the carrier subtree without starting its clock. The native canvas writer saved that subtree as `studio-game/artifacts/chicken-coop/coop-only.canvas`, a 10,511-byte canvas with two named simulation tables and a bounded `hen_poses` output. The ordinary native host runs that canvas directly. At graph tick 1,162, the carrier had delivered 193 predictions and the flock had published 772 poses. The standalone graph is served at [the coop's local graph page](http://127.0.0.1:47654/marble-studio/graph).

The owner described a coop that can decline a house's offer to join a mesh and request a minimal runnable harness instead. The offline export demonstrates the resulting boundary. The coop carries its controller and carrier tables and uses the shared runtime and row libraries. The pose boundary remains available to a consumer on its own clock. The existing canvas-kit transfer preserves a subtree and exposes its crossing wires as roots. Selecting a required subset of those dependencies and provisioning replacements on a blank host would extend that contract.

## Flat map and service cabinet

`studio-game/artifacts/blank-map/blank-map.canvas` is the saved base. It uses the native Walk / Collide board and the existing compiled Turing gravity law. `coop-map.canvas` mounts the existing coop canvas under `Chicken coop`. The local graph host switched to `coop-map.canvas` at port 47654. Its graph contains the service cabinet's walker and the coop's original carrier and flock controls. No furnished property was loaded for this work.

The authored camera is aimed above the default placement origin. Walk / Collide's ordinary spawn setback seats the player at (-9.38, 1.65, 12.06) metres. A jump under the scheduled native clock reached 2.128920 m and returned to the floor. A second check walked into the cabinet and stopped 0.25 m in front of its opaque panel. The cabinet's exterior is six panels. Its separately exported equipment graph uses the existing 20U rack, 1 kVA LiFePO4 UPS, 12 matching packs and their harness, with 11,880.96 Wh nominal storage. The UPS equipment is authored. Power delivery, inventory, tools, item spawning and the map's live Phong view are pending.

The henhouse's service door opens onto the outside. The run has a separate full-height gate and 2.28 m roof clearance to the cover supports. The updated still was rendered by the original Marble Studio Phong modules. Its scene import is also saved as a ZIP. The still is a separate Studio exposure. The ecology tests passed 11 cases.

`studio-game/Play.ps1` accepts both `-Instance` and `--instance` for a title registered under `studio-game/instances`. It attaches using the existing native peer receipt and verifies the process identity. Named attachment is join-only. The coop has a live graph and a hen pose stream. An end-to-end Play session still needs the existing input and Phong video boards and a corresponding device peer.

## Native Play for the flat map and coop

The playable saves and their device peers are in `studio-game/artifacts/blank-map/play`. Both use the existing Game I/O, Walk / Collide, Player Camera, Geometry Filter, Studio Phong raster, video matrix, and native device transport. The camera now starts at `(-6.7, 1.65, 9.38)` on the native walker, aimed toward the default placement. The renderer's geometry package comes through Turing's existing Studio property lowerer. It carries the plane and cabinet exterior plus the coop only in the loaded version. The mount rebases the flock's pose settings to its new scene origin and feeds the original `hen_poses` boundary into Walk / Collide. The tensor library's existing mint now also lays for a render rack with no spring or ray job.

The base and coop use independent native port ranges beginning at 18920 and 18940. The registered titles are `blank map` and `chicken coop`. The device-peer checks returned 318 and 239 native Phong frames respectively. Each sent WASD and mouse input through the actual native connections and observed the view change. The real `Play.ps1 --instance "chicken coop"` launcher started the Studio shell, whose control, display-info, and frame sockets all connected to the coop host. Both host canvases remained live. The coop continues to share the graph at port 47654. The test ran only the base and the coop saves. Inventory and item spawning remain outside this playable map.

## Prompt History

> continuation documents are being finalized and branches consolidated, you are going to be told how to administer to nine threads of progress as a coordinator. before that starts, while they finish, i wanted you to try to make a nice looking chicken coop in a simple farmhouse style made of pressure treated lumber and black tar and gravel roof, painted yellow with white trim, enough for several chickens, and make it a simple network driven vectorized chicken simulation made to hold a neural network machine like the ones already existing for the house, you'll need to make simple chicken meshes, simple graph networks that can evolve their neurons, where right now the neural network machines are only tested on linear blocks

> give them a feed spreader and wellness related to mucked percentage of the coop, try to support free roaming outside too

> i kinda think the coop should handle any number of sims and we make a food chain, plants, insects, chickens, decomposers or waste byproduct plants

> ok but i intended they all get laws in a dt system and they all get their own very simple neural structure surviving in the system according to real flows

> no they interact and that moves things are you even trying

> the key is we have a batched system to be efficient and they all have the same neural network system so we can try to optimize batches of different graph networks of small size and develop experiments in homeostatic learning

> cycyles and evolution, do we have them? or are we just burning the system down

> also if you could get this posting to a graph page I'd love to see it, uh, meowdoku has taken over responsibility for a graph presentation page, if we just make it able to handle lots of sources from any nodus wanting to run in our system, just knows to look there for posting state, I'd love to see the coop run until it's still

> do what neural networks do when they black out, jiggle some noise back into the web

> I didn't mean in the remaining creatures, you know, I meant to put new population in

> "strangeres" whenever there's a vaccum too hard on the system

> also let's put mucking the house and pen something that gets scheduled and a worker has some percentage chance of showing up, of being on time, of doing a good job, or else it has to be done manually by some means we'll put in later, probably just push button, for cleaning out waste and any decomposers in/on the waste, and we should try to work in temperature, time of day (sleep cycles), and rain state which all have their impacts on plants and insects and complex animal behavior that we'd simply model

> we just need the A and B dropdowns to contain an arbitrary number of live feeds with titles

> I don't want you running a house

> I want you running the coop

> just open the canvas that is chicken coop and down, put in only the data that needs

> you may have an opportunity here to make an operator that is, "give me this kit and all it depends on and nothing else" to make a coop only system with a blank map

> then chicken coop goes like, hey I'm connecting to you, house, and house is like "okay do you want to exist here based on our contract of being mutually part of a mesh based system we're making" and it's like "nah fam but thank you, just give me the basic harness I need from you to run this" and then it gets a specially mapped uh minimal cloning

> okay make that blank template from the existing house runtime, just gravity and a flat plane, then drop the coop canvas into it. don't run the furnished house or build the cloning operator yet

> so then, we'll also want to get Play.ps1 to be able to connect to any canvas serving up connections for controls and video, so that I can Play.ps1 --instance "chicken coop" and walk around with the chickens

> okay, you should be able to feel your way through getting that play boundary covered to finish our most default instance, plus a loaded chicken coop

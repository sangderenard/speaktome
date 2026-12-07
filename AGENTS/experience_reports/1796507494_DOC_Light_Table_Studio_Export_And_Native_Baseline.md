# Light table Studio export and native baseline

**Date:** 2026-12-05

## Later continuation

The complete Studio fixture with three lasers, SF5 prism, N-BK7 lens,
five T4 apertures and gobo produced three spots at
`engine_toy/artifacts/light-table-native-worker-gate/image-three-lasers-full/preview-000145.png`.
A separate wide ray frame used the existing Studio emissive light materials
for fill; the top-down frame at
`engine_toy/artifacts/light-table-native-worker-gate/image-three-lasers-top-low-fill/preview-000000.png`
uses only the two lower-power table lights with overhead and background rows
off. The gobo reaches the crop edge, but the mounts and riser are visible.
The timed flash graph also completed on this full fixture: four Studio light
receivers are bright for 0.001–0.101 s of a 1 s exposure and dark afterward;
the three lasers stay on. Its gate revealed that timed camera setup could
rebuild source roots from the unprimed fixture, giving 8,322 sensor roots
against 8,760 forward-field roots. The worker now reuses the primed timed
configuration for camera geometry updates. The corrected run completes, with
174 roots in the flash slice and 48 in the laser-only slice. The full image
had only two T4 field records, so diffraction and Phong/ray parity remain
open.

The prism now has a native planar T2 context from the canonical SF5
declaration. A three-lane native test matches independent Snell receiver
positions within 0.2 mm; the approved Release build and 42 focused Spectral
tests pass. A declaration-derived optical block aligns its center with the
laser axis. The actual Studio builder's three mounted lasers, prism and gobo
completed a native worker image with three separated spots at
`engine_toy/artifacts/light-table-native-worker-gate/image-three-lasers-prism-aligned/preview-000438.png`.
The fixed transport lanes are 450, 550 and 650 nm. The complete
prism/lens/aperture scene and Phong comparison still need work.

The live Studio Phong view now registers the laser's 16 forward-face triangle
samples as a light. Spectral derives its preview cone and radiance scale from
the named Gaussian beam; a browser capture of the mounted laser's red card
spot is `engine_toy/artifacts/light-table-preview/mounted-laser-phong-spot.png`.
The placed sensor card is now bound to Spectral's existing `VectorBack` from
its canonical front triangles, face declaration, sensor port, and Studio frame.
A complete native Studio-worker scene with the sensor card in place of the
gobo screen wrote `image-canonical-sensor/preview-000053.png` and
`vector_events.npz` containing 25,078 arrivals over 14 photon populations.
The focused optical suite passes 6/6. Prism transport remains open; these
events lack OPL and phase for later photon-history optic transforms.

The first assembled scene image now exists. Turing's Studio scene builder,
using the freshly exported 19-part engine_toy catalogue, places the real 633 nm
laser, f100 lens housing, mounted pinhole, and gobo screen with their machine
meshes and declarations. Two new adjustable post variants align the lens and
pinhole axes with the laser. The laser bridge was corrected to mark only its
16 forward face triangles emissive; other authored Studio lights were set to
zero in the test fixture. Spectral's full 256-row native worker image is
`engine_toy/artifacts/light-table-native-worker-gate/image-canonical-chain-complete/preview-000016.png`.
The final pass had 1,832 launched roots, 1,924 receiver photon rows, and 1,161
T4 field records with one T2 lens and four T4 apertures installed. This also
found and fixed a photon-map guard that had incorrectly required no more than
one receiver hit per launched root. Focused caustic/optical suites pass 10/10.
The fixed:3 red lane remains 650 nm, the Phong beam is still open, and the
prism and vector-mesh sensor stages remain to be integrated.

The managed Spectral worker now dispatches validated placed optics to the
existing native T1/T2/T4 photon path and uploads the resulting receiver rows
to Studio's caustic map. A real 128x128 static worker gate with a simple test
emitter/receiver and canonical placed housing lens completed with 30 photons
from 1,026 roots. A full declared aperture graph (laser bezel, both housing
rings, mounted pinhole) completed with 1,310 patches, eight field records,
34 receiver photons, and 2,052,194,304 bytes of three-band wave state. The
small pinhole uses a patch radius below its opening, per the existing rim
contract. A two-slice timed gate completed with 1,026 roots/28 photons in the
bright interval and zero/zero in the dark interval; the dark map was cleared
before its sensor sweep. The relevant focused suites pass 27/27, and Python
compilation and diff whitespace checks pass. These are worker plumbing and
resource receipts with test geometry, not a photo of the assembled machine.
The laser profile, full mesh occlusion, Phong beam, and staged prism/gobo
images remain to be verified.

Managed Spectral checkout 18 now compiles exact T2 lens payloads in rigid
world frames and resolves nonrail mechanical holders to those frames. A new
Studio declaration adapter lowers the real engine_toy plano-convex housing
and lamp lenses with catalogue N-BK7 dispersion and their geometric context
spheres. The optical chain, graph and declaration suites pass 39/39 with the
abstract tensor backend. The Studio photo worker still has to register those
payloads in actual transport. The earlier baseline observations below are
dated historical receipts; see `engine_toy/LIGHT_TABLE_CONTINUATION.md` for
the running status.

The adapter subsequently gained native proxy-group and context registration.
An off-axis 633 nm ray through the actual housing declaration reaches a
downstream triangle with position, direction and OPL matching the same-lane
`CompoundLens` oracle. Twenty-two focused Studio declaration, mechanical,
graph and native context cases pass. The photo worker remains on its separate
GLSL path, so this native result is not a Studio photograph.

The originating history was reread after the owner's vector mesh sensor
question: outer `8cdba76` defines the card's meshed front face and Spectral
`22b78a7` defines `VectorBack`'s per-population photon events. Turing
`be0fc375c` originated the Studio station but omitted `sensor` from its photo
declaration packer; the managed Turing continuation now carries it. Native
CPU photon records now expose completed-lens and non-delta history bits.
Studio's existing caustic photon ABI accepts a conversion of the first
post-lens receiver strike, and its map gained an upload path for those rows.
The conversion now refuses a source wavelength different from the native T2
refracting lane. Focused native, declaration and caustic suites pass 13/13;
the changed frequency-guard suite passes 8/8. The worker has not installed
the native path or instantiated a `VectorBack` from the card mesh.

The existing `create_native_t5_tracer` now optionally installs placed lenses
by appending two T2 trigger triangles per singlet to its lossless packed Studio
scene and registering the actual conic context. A packed-scene test checks that
authored indices and material bytes stay intact, the lens-completed receiver
strike converts to a caustic photon, and `VectorBack` accepts it on the front
face. A source-population helper replays Studio `SourceRec12` roots through the
same native scene and drains photon rows incrementally. The four focused
optical tests and the combined optical/caustic/atlas/native surface suites
pass 18/18. The photo worker still has to dispatch that population and install
the declared T4 apertures before a full light-table photograph is valid.

The next continuation lowered the canonical laser bezel, both optical
housing rings and the mounted pinhole to `LivePhysicalAperture` using each
declaration's opening/thickness and its own machine mesh's outer radius.
Their declared world frames and wave context spheres are retained. The
existing `stop_rim_wave_regions` and `wave_context_nodes` compile rotated,
edge-aligned T4 patches; the 633 nm laser bezel has 105 at a tested 60 um
patch radius. The native optical graph installer accepts them, and a test ray
through one patch yields a T4 field record. The combined relevant suites pass
27/27. Full millimetre-scale ring coverage has a material cold allocation
cost; the Studio worker still needs bounded installation and a real photo.

The cold resource audit then found `wave_cohort_lanes=32` reserved
1,761,607,680 bytes for the 105 laser patches. Native already exposes
`wave_cohort_lanes` through `ensure_pipeline`; setting it to one for a
one-band photon pass kept the full graph under 64 MiB with a field record.
The Studio root-population helper now optionally installs the compiled T4
graph beside the existing T2 context and returns telemetry from native wave
arenas. A test root through the canonical bezel rim, exact housing lens, and
receiver generated both a field record and a post-lens photon row. The same
27 focused tests pass. Multiband/full-bench resources and the actual worker
photo remain open.

## Observations

The reviewed Turing Studio optics station landed on main as `f8cfea64f524dabc147300992391afe65361594a` (PR 1787). The live Turing checkout remains an older, dirty checkout used by running Meowdoku servers; it was not changed.

In managed Turing checkout 18, `web_export.py` omitted `marble_optics_station.js` and `marble_table_setup_view.js` from its static copy list. The latter was caught by the existing import-closure test. Both are now listed, and a new focused assertion covers them. Five focused export tests pass. An actual isolated `--skip-boards` export produced 17 `lightTableParts` and both JS modules. The isolated browser page booted. Its own Phong capture shows a 633 nm laser mounted on a post on the product table at `C:/dev/Powershell/engine_toy/artifacts/light-table-preview/mounted-laser-phong.png`. It does not show a beam footprint.

In managed Spectral checkout 18, the existing `_spectral_kernels` target built successfully with one compiler job and a timeout. The existing forward, one-band exact compound-lens through T4 aperture test passed. No Spectral source was edited. The result proves the prior camera-axis route, not a placed light-table optic. The Turing server drops `optical_elements` while validating fixture input, and the Spectral worker cannot install declarations it never receives. The native PLENS path is still +X-oriented. The broader context, phase, footprint, and Studio parity work remains.

Later in the same session, managed Turing checkout 18 gained strict photo-boundary validation for `optical_elements`: the real engine_toy catalogue supplies each declaration, placement frames must be proper rigid transforms, and a part's declarations must be complete. The photo bridge now retains the validated records in its fixture config. A test with the real plano-convex housing and 633 nm laser passes, including refusal cases; the entire `test_meowdoku_marble_photo.py` file passes 33/33. The earlier sentence about the server dropping the records describes the state before this change. Spectral still does not install them, so no light-table ray result is claimed.

The managed Turing edits are uncommitted. The older plan explicitly says nothing is committed unless asked. The isolated export and screenshot are local artifacts, not a server deployment or finished ray photograph.

## Next Steps

Carry `optical_elements` through strict server validation to Spectral; use the existing parametric T2 and T4 infrastructure to implement an arbitrary-frame lens and context crossing, then photograph the first light-table rung through Studio. See the companion stub and `engine_toy/LIGHT_TABLE_CONTINUATION.md` for exact status.

## Prompt History

> engine_toy\\LIGHT_TABLE_CONTINUATION.md

> they are out of credits, I'd like you to take the work up

> Yes, build and verify

> capped may have been a tool claude made for ourself or unique to the branch checked out for it, it was just meant to be a shield against memory getting out of hand

> continue on do you need any guidance

> contextual boundaries are going to become key to something later, when we put together optic transform functions from tuned smoothing of the photon history on a bench being run

> I was thinking vector mesh sensors are the closest thing we have to the boundary for that?

> the agent who worked before you, who made the continuation file you read, go read their commits on the branch that made this a thing you even have to do and then figure out the landscape instead of just doing nothing

The supplied top-level `AGENTS.md` said to use existing mechanisms as written, preserve the distinct repositories, read the shared guestbook, and ask one precise question when unsure. The handoff additionally carried the owner's instruction that Studio is the presentation engine, its light table is an optics station, and native builds require approval.

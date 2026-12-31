# Grand Printing Press row and ports audit

**Date** December 29, 2026  
**Scope** Alpha Grand Printing Press, the maintained Tensor Printing descendant, and the Fabricator ink head.

## Found implementations

The Alpha implementation is in `C:/Alpha/Alpha/import_uuid/tests/original tests/Level 16/Development/Krillin/life 2/hotrodprintingpress.py`. `GrandPrintingPress` registers glyph tensors and kernel callables by name, stores intermediate tensors, and runs named pipelines. The neighboring `printshop2.py` contains sheet allocation, pigment and paper properties, convolution-based bleed, and the shop coordinators. `printshop.py` is the other queue-oriented consumer. The packages include GUI and document tooling in the same Python modules as the tensor rules.

The later SpeakToMe version is `tensorprinting/press.py` with coordinate utilities in `tensorprinting/ruler.py`. It uses a two-dimensional mutable page, dynamically loaded glyphs, and Python callback lists. A callback can run after each glyph and again on finalize. It has no job or sheet lifecycle and no color-channel or nozzle representation.

Fabricator already has the physical half of the architecture. `engine_toy/fab_chips.py` plans alternating ink-head sweeps on a standard KPath step tape. The existing tape has axes, interpolation, a tool selector, ink enable, power, event ID, and token. `engine_toy/fab_process.py` evaluates the swept tape segments and marks PCB legend dots only where the head fired at the workpiece. Its material ownership and output are PCB-specific. The office laser's separate paper-feed packet can track paper and jams, but it does not transfer or deposit a photo page.

## What ran

- The maintained package imported and constructed a 9 by 13 canvas with the actual NumPy tensor backend. Writing a 2 by 2 glyph through the real method failed because it calls a tuple-shaped property as a function. Finalize passed the tensor as an extra argument to the bound clamp method. Font loading failed when the Pillow pixel sequence was sliced and would also reach the obsolete tensor factory name. The ruler returned an x,y pair from both physical and count inputs, although the caller unpacks it as y,x. An asymmetric placement test should guard the eventual adapter.
- The exact Alpha blend method body was extracted for an isolated compiler probe. The unmodified arithmetic and declaration of three 4 by 4 float64 inputs lowered through Turing's public entry and executed through the compiled LLVM artifact. It matched the original eager Torch operation exactly on the probe. This establishes the basic arithmetic boundary, not a placed Nodus row.
- The exact Alpha paper bleed method failed on two rank-2 masks and on one rank-3 color image in the current Torch build. Its reflect-pad/convolution rank handling needs repair. The implementation is also a box average whose width follows the whole page size, so it cannot stand in for a calibrated nozzle footprint or a diffusion length expressed in paper units.
- Numerical receipts and the probe are in `F:/scratch/jade-denoisers/press-audit.log` and `audit-press.py`. The Alpha archive was read in place.

## Row difficulty and candidate ports

| Boundary | Inputs | Outputs | Difficulty |
| --- | --- | --- | --- |
| Blend / spot-color kernel | Glyph or image plane, background, coverage mask | Blended linear plane | Small. Numerics already passed LLVM parity. Use declared tensor shapes or the existing supported runtime-span contract. |
| Contact-sheet compositor | Ticket, authored page dimensions in mm, DPI, font and asset handles, page placements, display-referred images | Page raster handle, page geometry, receipt | Moderate. Separate font/layout work from the scheduled numeric row. Use explicit immutable assets, clipping, channel layout, and one color conversion. Move effects with full-page semantics out of per-glyph callbacks. |
| Raster CAM | Ticket, raster handle, paper placement, ink profile and active swath geometry | Existing KPath tape, swath/drop payload handle | Moderate. Reuse the existing motion tape and link payload handles to its event tokens. Cam receives page data and returns a job. |
| Gantry and paper | Tape, queue and ack fields, stock and tray state, loaded-sheet pose | Position, swath token, completion/fault, completed sheet handle | Substantial. The existing gantry clock and event acknowledgement can be reused. Paper stock, hold-down, registration, and pickup need actual state. A cancelled or interrupted job needs consistent ink, page and custody accounting. |
| Bubble-jet and absorption | Swath token, actual head motion, calibrated drop volume and spacing, oversampling factor, current paper moisture/ink | Deposited ink and updated sheet state, linear reflectance after development | Substantial. The archive supplies a precedent for pigment and bleed, but dose, dot spread, timing and safe reduction still need an explicit lawful model and tests. |

At 300 dpi a landscape A4 page is about 3508 by 2480 pixels. Four times oversampling per axis with four float32 ink planes requires about 2.07 GiB for one page buffer alone. Use swaths or haloed tiles and verify conservation and continuity across their boundaries. Reduce simulated reflected light to the output pixel grid in linear space. The drop lattice should stay registered to physical coordinates across swaths, so increasing oversampling changes numerical resolution while keeping paper, head and ink settings fixed.

The fastest useful installable slice is a composition row and a named typed blend kernel. For the dedicated rack-depth gantry, pass authored raster swaths through the existing motion tape and extend workpiece state for paper. Keep jobs and replies asynchronous on scheduled graph ticks. A full row test still requires an authorized disposable Meowdoku graph and the fitted motion/stock route. The audit did not launch a Nodus instance or install a printer.

## Prompt History

> oh you know what it should be a gantry vector inkjet machine, rack depth, that's real and serious photography

> give it oversampling on the bubble doing a real dispenser ink and paper simulation we then scale down

> you can't use pdf skill this is a machine sim

> look for the grand printing press, audit the difficulty of making it a row with ports

> it could be in alpha which might still be in c: or ai projects or something

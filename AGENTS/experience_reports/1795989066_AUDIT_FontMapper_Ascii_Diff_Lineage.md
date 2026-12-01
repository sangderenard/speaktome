# FontMapper and ascii_diff prototype review

The owner selected the second teal robot, made by Turing's clean-trained `AsciiKernelClassifier`, as the visual reference. The original PNG and three channel ID grids are preserved under `C:/dev/Powershell/artifacts/fontmapper-ascii-lineage/clean-rgb.png` and `clean-glyph-ids.npy`. The aligned RGB tile driver calls the actual classifier once per batch of single-channel tiles and redraws the selected white-on-black font bitmaps. Turing's terminal driver handles RGB differently.

## Source and qualification

| Prototype | Evidence | Boundaries |
|---|---|---|
| FM38 | SpeakToMe `9d68f23`, `fontmapper/FM16/FM38.py`. The pinned functions supplied 15 glyphs × 7 variants, character-major labels and independent stochastic noise/blur. CharSorter is a Torch CNN with supervised class-ID training. | The data preparation executed on CPU in float32. The FMS6 serving variant omits training distortion. Checkpoint compatibility includes glyph order and font. |
| SpeakToMe timesync and ascii_diff | Both import FontMapper's modular `obtain_charset` (`8a49b10`, 2025-06-10). The standalone clock-derived package arrived in `de380b8`, 2025-06-20. Its batched classifier chooses minimum mean absolute mask difference. | Reading the package history establishes builder reuse. It does not establish equivalence to FM38's learned CharSorter. |
| Turing ascii_diff | Import `62d826b7` and reorganization `686ae441` on 2025-08-18, followed by `e9ec7138` on 2025-08-19. Current reviewed head `24be64df`. Its builder produced all 105 selected FM38 masks byte-for-byte. Its default classifier fits one clean mask per glyph with NDPCA3Conv3d, a linear readout, Adam and one-hot MSE. | The result covers the supplied Consolas and ramp at size 8. FM38 and Turing differ in their maximum-height handling for negative vertical offsets. |
| Turing ascii_render and ascii_diff terminal driver | On an actual changed frame, `AsciiRenderer.to_ascii_diff` wrote ANSI sequences and returned an empty string. Source creates a StringIO, leaves redirection commented, and then reads the empty buffer. The frame buffer supplies tile coordinates and the drawing routine expects pixel coordinates. The driver averages channels for glyph selection. | A terminal run does not reproduce the aligned RGB PNG contract. The cache key excludes epoch limit and epsilon. Constructor setup trains even with distance matching selected. Targeted renderer, frame-buffer and NN tests yielded 4 passes and 2 skips. |
| Nodus small graph | The existing `nodus/examples/tensor_network_row.py` was trained on actual FM38 examples, with 40 input pixels, 24 hidden units and 15 score outputs. Public Turing source entry → repository SSA → LLVM DLL → three installed Nodus canvas rows. | This local experiment ran inference on the canvas. Training was offline. All 7,680 image IDs matched eager execution. One warm full-frame transfer/step/readback took 11 ms. Architecture and optimizer budget differ from the Turing convolution. |
| WebAssembly | Turing emitted a 5,346-byte core from the small row's repository SSA. An offline HTML file classifies local images in the browser. Headless Chrome's default robot RGBA matched the Nodus PNG SHA-256 `10d62060ef06d76c5461ee420e605c33cdb77378ec94c3eff648ccbf740bb1cb`. | This verifies the small row in a browser. For the actual convolution, capture produced 51 operations. The linked captured-program bridge stopped at `fused_program_to_process_graph` with `KeyError('slice')` before target emission. Direct fused Wasm diagnostics flagged axis-0 reduction and indexed stores. Other source submission routes were not qualified for that classifier. |

## Reproduction and findings

The comparison used the same 320 × 320 RGB source, grid of 64 × 40 characters, 5 × 8 pixel Consolas masks, 15-character ramp and additive aligned RGB planes. On the original clean-trained run, Turing recognized 15/15 of its clean masks, 26/105 independently distorted draws from the FM38 mask families, and classified 7,680 robot channel tiles in 3.06 s on one OpenBLAS thread. One fresh augmentation of each of the 105 training examples given to the convolution for the same 20 epochs scored 6/105 on the distorted draw. These two convolution runs had independently initialized spatial taps. The draws share underlying glyph masks. Scores measure variant recognition and do not establish image fidelity or an optimum training schedule.

Of 709 robot channel tiles with mean intensity at least 64 and standard deviation below 8 on a 0–255 scale, the preferred model picked `@` on 708 and space on zero. The small Nodus row trained on a distorted draw picked space on 546. Holding the small network, 600 Adam steps, initialization, labels, batch size and tile data fixed, repeating only the clean masks gave 709 `@`s, while using all seven undistorted contrast variants gave 709 spaces. The two previews use the same rendering rule. The contrast variants give light and dark uniform patches the same space label.

Retraining the first convolution run did not reproduce the reference. Its optimizer seeds Python and NumPy, while spatial taps draw from Turing's separately seeded `abstraction_methods.random.Random`. The original per-channel ID grids and PNG retain the approved rendering. The original training process exited before the weights were serialized. A second, explicitly seeded fit uses the existing Model.save_state/load_state path in `render_reference.py`. The pinned state and its seed-0 render have separate filenames. A fresh process reproduced that checkpoint's pixels. The original and new render are distinct fixtures.

The original FM38 data prep, comparisons, overlay-free renders, fixed-weight inference driver, Nodus row request and browser proof are in the local artifact directory. The comparison leaves the historical sources and deployed Meowdoku service intact.

## Prompt History

> can you examine the training material glyph bitmask builder and classifier prep and learning, can we find if that pedigree shows up in more mature code later anywhere, and then perhaps we can look at trying out a simplified demo compared to the font mapper, we lift exactly the training prep, we put in a little graph with a few nodes and maybe let it genetically evolve or something more interesting and impactful but still just the classifying gauntlet with some contract, then produce images from images with the font reproduction intermediary, because it is python prototype it can run on meowdoku

> oh, ascii_diff and the ascii driver, we might be able to fully complete them now that we can lower nn to llvm

> torch and numpy can be directly converted in most cases to abstract tensor if it isn't already using abstract tensor, which now can lower to llvm fortran or c

> or web assembly for live webpage inference

> if the limiting factor of the old work was speed we could conceivably put it on a nodus canvas?

> keep me in the loop because this is deeply my specialized code

> the two versions, are they like our contour finding vs color matching or what is their difference in the two images.

> the second image wins so decisively that we need to move to supporting ascii_diff the more mature version I think, but they all need vetting and review as old prototypes being searched through

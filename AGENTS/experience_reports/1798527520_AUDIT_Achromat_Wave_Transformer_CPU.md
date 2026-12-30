# 500 mm achromat wave-transformer CPU study

## Scope

Benchmarked scalar field evolution from the authored 500 mm f/4 achromat’s existing handoff through four 0.75 mm steps to film. Training used native T4 basis responses at 450, 550 and 650 nm. The learned complex-linear step maps were verified through the AbstractTensor NumPy transformer against the Torch training model. The CPU size sweep used 550 nm from 512² through 8192².

## Observations

The native 8192² propagation followed by camera-window readout took 1.25 s for four steps. The calibrated 1280² camera-window rollout took 43 ms with worst-case 0.0165% intensity L2 error and 0.072 mrad bright-region phase RMS over five held-out mixtures. One-time camera calibration took 67 s and stored a 400 MiB basis. Direct modal superposition through the same camera decoder took 41 ms. The same calibration basis accounted for the performance gain in both paths. The dense 8192² candidate from a 2048² basis took 1.59 s compared with 1.26 s for native T4 and had 2.53% worst-case field error.

The smooth phase-mask and grating stress fields exceeded the modal fit budget. Both were rejected by the tested disjoint input probe at a 0.5% threshold. The camera path is a narrow repeated-exposure optimization for a fixed lens and pupil field family. Native T4 covers unrestricted fields. Full timing and error receipts, checkpoint, scripts, and images are in `F:/scratch/woodland-bdpt/optical-transfer/achromat-t4/wave-transformer/README.md` and the files alongside it.

## Prompt History

> okay train the transformer on the actual 500 mm achromat and see if it holds phase and diffraction over multiple steps on fields it hasn't seen. compare it to T4 on cpu at the same accuracy and show me the resulting images, wave simulation at obscene resolution is very expensive, while matmul is not, let's see if we can find break even in high quality and the trends on either side, feel free to go up to 8k^2 ceil_pow_two

# Cornell MTL Phong translation boundary

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `1df6b6ee7ec5401f99a0942ec8aadbdb`

## Environment

Current Turing `origin/main` 398cf7d2, local Spectral OBJ importer, and `C:/Users/alber/Downloads/CornellBox.zip`. Read-only source and archive inspection.

## Steps to Reproduce

Read `CornellBox-Original.mtl` in the ZIP and trace the existing `camera_designer/obj_loader.py` parser through Turing `obj_assets.py` to Studio `updateSceneMaterialRows()`.

## Logs and Output

All eight Original materials have `Ka=Kd`, `Ks=(0,0,0)` and `Ns=10`; the light has `Ke=(17,12,4)`. The Spectral loader carries `Kd` to PBR albedo, `Ke` to PBR emission, and maps `Ns` to roughness, but discards `Ka` and `Ks`. Turing returns only the PBR16 rows. Studio copies `white_plaster` into every imported Phong row; that preset uses specular strength 0.025 and shininess 4. This proves a narrow imported preview finish mismatch while preserving the earlier verified diffuse/emission translation. The owner confirmed Cornell works, so this does not reestablish the old dark-scene symptom.

## Attempted Fixes

No source edit or browser upload. Recorded the exact boundary in ticket version 13.

## Current Status

The local OBJ chooser still needs direct end-to-end verification. A reviewed finish-fidelity change would have to carry authored MTL Phong properties through the existing importer and material tables. See `todo/cornell_mtl_phong_translation.stub.md`.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> cornell uses basic materials while we use a custom material system make sure we're translating

> i can confirm cornell box is working

> be sure to mark tickets closed when they're done

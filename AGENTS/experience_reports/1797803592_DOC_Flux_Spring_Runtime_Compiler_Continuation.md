# Flux spring runtime compiler continuation

December 20, 2026

The compiler handoff at `turing` branch commit `7f8b6ff00` was resumed on
canonical main `4938e4cf1`. Turing now lowers runtime float gather with
independently shaped selector axes and runtime scatter with checked update
geometry. The previous count-transport reproduction passes, and the real
spring length/direction source slice revealed and repaired an aggregate-view
metadata accounting defect. CPU scatter uses the repository reduction kernel.

Turing's edge gather, neighbor gather, and scatter regions emit checked SPIR-V
and GLSL products. Nodus adopts their runtime extent references and reads its
own actual tensor descriptors before dispatch. The Vulkan crossing against
copies of the current native studio DLLs passed eleven cases, including
empty selectors, variable widths, repeated indices, and correct rejection and
recovery. The native scheduler owns time and the test only submits and reads
FIFO messages. Nodus adopter regression passed nine tests. The test-only row
plugins do not change the live house assembly.

Full-source lowering of `flux_spring_step` remains with the owner. The checked
geometry of the short regions is established. The whole-module GPU wrapper and
remaining mixed broadcast/reduction regions still need full-source evidence.
The exact owner command, runtime product checking driver, test commands and
limitations are in `turing/docs/hazards/20261220T215228Z_main.md`.

## Next Steps

Run the retained full source via the Nodus row compiler and test both graph
sizes in `turing/tools/flux_spring_row_continuation.py`. Inspect the full region
plan and complete ordered GPU deployment with the same compiler and graph.

## Prompt History

> You're on a high model now, you can delegate to 6.2Sol or lower, please take all this continuation on at once, their compiler, their video work, AND your new wear/damage/material history work

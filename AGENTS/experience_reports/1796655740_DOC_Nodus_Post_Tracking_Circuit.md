# Nodus post tracking circuit

**Date:** 2026-12-07 UTC  
**Scope:** `engine_toy` workspace checkout `codex/post-sympy-nodus-circuit`

## Observation

The electric post now has five SymPy-authored component products compiled by Turing and loaded as native Nodus rows: loaded potentiometer, integrator, bridge, back EMF, and a drive row that composes the winding and screw equations. One Nodus canvas hosts separate tables for each placed MachineSim post. The caller sends one scene `dt`; the native graph returns integrator and force outputs. The MachineSim slide advances under the resulting force, and the caller receives height, target, error, current, force, and `jointHeightM` on each tick.

The two-post native test passed with one post assigned a height above its starting position, then a height below it; the other remained at its starting height. A separate six-second demo saved `post_tracking.csv` and `post_tracking.png` under `C:/Users/alber/AppData/Local/Temp/post-tracking-evidence`. Its recorded errors were 9.966 mm initially, -0.109 mm at 3 s, and 0.565 mm at 6 s after the target reversal. The final test receipt was `2 passed in 74.30s`; that run reloaded verified native products, while the previous fresh product compile passed the first tracking test.

## Failed experiments retained as findings

- The C row emitter refused `llvm.rint.f64` when SymPy's lexical printer created a unary negation or an exponential brought in Turing's general unary helper. Printing authored operand order avoided the unnecessary unary path for simple rows. The exponential drive row uses Turing's LLVM backend.
- Nodus's current scheduler selects the first outgoing edge from a row output contact. Branching one winding output to a current sensor and screw left the screw force at zero. The winding and screw SymPy expressions are composed before compilation, and separate loaded potentiometer tables feed the two intended circuit branches.
- The first post plant used only the translating post mass. Its velocity hit opposite speed caps on alternate ticks after target reversal, yielding a flat height trace. Reflected motor rotor inertia through the screw lead fixed that discrete oscillation; the revised plotted trajectory moves continuously.

## Prompt History

> "You can see though i think how all this can be connected? The current deliverable goal is showing we can wire up the controls and demonstrate the post can track a assignable and report its error along the way"

> "my personal preference is to use nodus and bake sympy laws into electrical components and we form the real circuit interior of the device, it's load becomes reactive on the machine sim graph, because internally we are actually doing all the intricate work"

> "if you give studio a canvas to pair with, that can sync all the dt of any sub-item, just by giving the dt from the studio over to the nodus canvas level"

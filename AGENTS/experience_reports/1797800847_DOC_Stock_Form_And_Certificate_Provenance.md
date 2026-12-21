# Stock forms and cabinet certificates

2026-12-20. Follow-up to `engine_toy/bulletin/raw-stock-failure-survey-2026-12-20.md`.

## Implemented

- `house_stock.FORMS` keeps the supplier's geometry and sales unit for each exact catalogue definition. The opening chassis heat is the lab's 1.2 mm × 600 mm × 600 mm prepared A36 blank. The 16 ga sheet remains available as a separate purchase form. PCB stock is the etcher's 1.6 mm × 230 mm × 160 mm blank, with the former 100 × 160 mm form also available. The added blank price estimates are scaled from the related existing purchase forms.
- Each paid order and exact catalogue form hash to a stable 23-character heat token. A parcel's inventory item carries the same lot/heat, exact form, dimensions, marking and sales unit as its arrival record. The office stores receipts in its purchase ledger and replays them to the cabinet after an interrupted card or a fresh lay. Cabinet duplicate checking preserves one certificate per heat. Prior orders which have no stored receipt retain unknown historical details.
- Turing's package emits `map_stock_form` and the form key and physical object identity on `map_stock`. Nodus's mill stores the actual purchase form and identifies it in its lot query answer along with the familiar certificate properties. Sizes are metres, except mass in kilograms. For old records the absent form details remain unknown. The native unit register still uses the original binary record size. Cabinet row settings, query packets and drawer slots have their original layout handling.
- The existing Fabricator Server order chip now has a distinct stock-arrivals mailbox. Its field_mail row and the new cabinet intake pin carry one complete purchase receipt at a time. The house builder cables this physically. The brake's certificate request and answer are wired to the cabinet as separate FIFOs. The graph is advanced by its own scheduler.
- Existing references supply additional stock properties without invented distributions: steel thermal conductivity, wood's radial and tangential elastic moduli and cutting energy, PP bulk elasticity and heat conduction, bulk conductor density and modulus, and FR-4 density, modulus and thermal conductivity. Unknown values retain zero in the optional slots. A36 yield and tensile values sample at or above the grade minima already declared in milspec; the original elongation proxy is unchanged.

## Verification

- `python -m pytest engine_toy/tests/test_house_stock.py engine_toy/tests/test_fabricator_outputs.py -q` with system Python and workspace PYTHONPATH: 10 passed in 13.60 s.
- C++20 syntax verification passed for the two cabinet source units, the relevant builder sources, and the extended existing cabinet graph test.
- An isolated native cabinet-row test directly called each real row's execute_stack with a simulated table object and FIFO access. The office-arrival message was certified, journaled, stored, indexed, queried, and returned the exact purchased form, 1.2 mm thickness, quantity and parcel identity. The old drawer slots and old query answer packet remained readable. No graph advance call was made.
- The existing records_cabinet_test graph target now includes office mail, exact form, specification bounds and legacy record cases. The full house and its GPU presentation are being handled by the parent agent.

## Remaining work

- Physical delivery to each manufacturing supply point still needs a stock withdrawal contract, unit conversion where spools are consumed by length, and identity-preserving remaining stock/offcuts. The current office parcel carries its certificate provenance but many native fabricator stock counters have no lot-aware material custody.
- The programmer's purchasable packaged IC stock is still distinct from a wafer; missing historical starting lots identified in the survey still require evidence of actual grade/form. Local defect properties, inspection and contact-dependent tool wear belong to subsequent work.
- A native full-house lay has not yet verified the new office receipt cable and the brake's cabinet exchange.

## Prompt history

> You're on a high model now, you can delegate to 6.2Sol or lower, please take all this continuation on at once, their compiler, their video work, AND your new wear/damage/material history work

> Own the raw stock provenance and certificate work from engine_toy/bulletin/raw-stock-failure-survey-2026-12-20.md. Implement and test preservation of precise form/dimensions/units, distinct heats, safe legacy handling and meaningful material history from purchase to native cabinet and inventory using existing machinery.

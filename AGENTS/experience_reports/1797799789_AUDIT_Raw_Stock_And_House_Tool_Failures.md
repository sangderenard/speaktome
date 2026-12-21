# Raw stock and house tool failure survey

December 20, 2026. The detailed report is in `C:/dev/Powershell/engine_toy/bulletin/raw-stock-failure-survey-2026-12-20.md`. It inventories the current stock metrics, describes common failure conditions and their necessary material/operation data, identifies which house tools have existing processes, and ranks the work by reuse, physical consequences and current integration readiness.

The audit verified 15 certificate materials, 20 raw-stock forms and 14 opening heat records. The 148 Studio bridge materials all pass `material_physics.check()`. The packaged house has 16 fabricator declarations, six of which lack product/stock/recipe entries. The concrete integration gaps are exact purchase form and dimensions lost on the `map_stock` / `StockArrival` path, possible duplicated same-order 4130 round-bar heat identities, six missing opening lots, discrepancies between the prepared lab sheet and purchased thickness and between the board blank sizes, and the programmer's use of a wafer lot for a packaged blank IC. The native cabinet and Material Library already have the relevant query/wear ports, while manufacturing jobs have yet to use those requests directly.

No code or live runtime was changed. The report recommends first correcting stock and lot fidelity and connecting the existing cutter/brake/inspection chain to actual Nodus inventory geometry, then PCB and harness fabrication, printing, machining, welding, winding, woodwork, construction and maintenance. It includes external engineering references and distinguishes measured or authored data from metrics needed for future models.

## Prompt History

> do a survey on raw stock metrics and make sure they contain relevant details to common failure conditions then examine the tools in the house and determine where we should invest in probabalistic failure or ware or other consequences

# Flux spring whole-source lowering

Run the exact owner command in `turing/docs/hazards/20261220T215228Z_main.md`
after `python -u tools/flux_spring_row_continuation.py prepare`. Inspect the
retained, audited whole source and native LLVM behavior using the provided
`cpu` subcommand. Check GPU region coverage and construct the authored ordered
shader deployment using the existing row flow. Confirm remaining runtime
broadcast and axis reduction coverage. The direct gather and scatter GPU
regions already pass the bounded native scheduler crossing.

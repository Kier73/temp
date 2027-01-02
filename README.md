# TEMP (`tempsynth`)

TEMP builds deterministic, manually specified models, active Boolean synthesizers, and verified observation-to-silicon pipelines using the Python standard library. It consumes revision-pinned observations and model graphs to emit content-addressed receipts, exact quotients, and Verilog-2001 RTL artifacts.

## Ecosystem Role

- **Consumes:** `Virtual-Layer-Dynamics-main` (e-graph circuit optimizer), `FileVisor-main` (range reads and CAS writeback), `Structural-Vision-main` (attention provenance), and optional `Intelligent-Emulation-main` and `vDNA-Lang`.
- **Produces:** `tempsynth.observation-to-verified-silicon` capability envelopes, manual/active Boolean models, Q16.16/Verilog RTL lowerings, and E-CPU checkpoint interchange receipts.
- **Used by:** `Intelligent-Emulation-main` (genome bridge) and `E-CPU-main` (DAG checkpoint interchange).

## Run and Verify

- **Runtime:** Python >=3.10 (0 mandatory dependencies; optional `iverilog`/`vvp` for RTL simulation and sibling `FileVisor-main` for bridge tests).

```sh
python -m pytest --ignore=tests/test_observation_to_silicon.py -q
python -m pytest tests/test_observation_to_silicon.py -q
python -m examples.manual_xor
```

- Fast suite (computed live, zero manual `PYTHONPATH`): `397 passed, 21 skipped, 10 subtests passed`.
- Observation-to-silicon suite (computed live, full synthesis): `7 passed`.
- `manual_xor` example (computed live): `9` parameters, exact 4-row XOR table, exit code `0`.

## Layout

- `tempsynth/`: dependency-free synthesis, planning, acquisition, epistemic, and RTL lowering modules.
- `capabilities/`: SHA-256-sealed `tempsynth.observation-to-verified-silicon.capability.json`.
- `examples/` and `fixtures/`: runnable manual models and controlled range-transition fixtures.
- `tests/`: unit, bridge, synthesis-lab, and observation-to-silicon verification suites.
- `docs/`: design principles ([docs/THEORY.md](docs/THEORY.md)) and milestone inventory ([docs/STATUS.md](docs/STATUS.md)).

## Boundaries

- Unit and synthesis tests verify declared finite specifications only. They do not claim gradient-free replacement of general neural training.
- External repository-exchange fixtures remain unverified challenge-only inputs. Lexical overlap never promotes to a verified label.

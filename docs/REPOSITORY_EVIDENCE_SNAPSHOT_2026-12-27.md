# Repository Evidence Snapshot — 2026-12-27

## 25-peer exchange epoch

- Repository: `Kier73/In-Formation-Space`
- Workflow run: [52037617966](https://github.com/Kier73/In-Formation-Space/actions/runs/52037617966)
- Source commit: `9e847b753e1bc9b46e7efd72b4e36a7d1f0183ac`
- Exchange epoch: `exchange-ledger/2026/12/27/013104Z-run-52037617966-attempt-1/`
- Summary file SHA: `e0d0f6e3e7eafbd7516477e16e138751d737d7e9`
- Summary digest: `af58786607e1172d28fa2977e872c21a0fda27ece04c27d631b080fb23884416`

### Exchange counts

| Measure | Count |
|---|---:|
| Public peers observed | 25 |
| Unavailable peers | 0 |
| Withheld private/unknown peers | 0 |
| Directed exchanges | 600 |
| Complete inboxes | 25 |
| Structural candidates | 1,202 |
| Lexical candidates | 414 |
| Contract candidates | 142 |
| Typed claims | 520 |
| Source test evidence | 267 |
| Source invariants | 459 |
| Source operations | 1,952 |
| Schema contracts | 100 |
| Workflow pins | 32 |
| External reading assignments | 163 |

The exchange summary's claim boundary is explicit: typed README claims are textual and unverified; signatures, schemas, assertions, tests and workflow pins are static observations; contract matches and structural/lexical relations are candidates; external paper matches are retrieval leads only. None is semantic discovery or independent verification.

## 25-peer CPU byte n-gram training

- TEMP trainer commit: `03fe1e78ee8fae56014969e7d053e3d510d4e6b5`
- Input artifact digest: `1b88b67bd8cfb132663b318f4dd9b57eac528847348ae9c4fc76460e0405e956`
- Backend: CPU
- GPU required: false
- Training job: successful
- Training artifact: `exchange-byte-lm-52037617966-1`

### Split

| Partition | Repositories | README documents | Directed messages |
|---|---:|---:|---:|
| Training | 15 | 15 | 210 |
| Validation | 4 | 4 | 12 |
| Challenge | 6 | 6 | 30 |

The challenge set was `Virtual-Layer-Observer`, `V.I.P`, `temp`, `Intelligent-Emulation`, `Agent-Improv` and `formal-papers`. Formal Papers and Agent-Improv were not used for training or validation.

### Model promotion

| Corpus | Selected order | Validation gain fraction | Challenge guard ratio | Result |
|---|---:|---:|---:|---|
| Directed exchanges | 3 | 0.5125261734 | 0.5113060052 | ACCEPTED |
| README documents | 2 | 0.2988058165 | 0.7939152277 | ACCEPTED |

Fingerprints:

- Directed exchanges: `69e0cf2dda4b5c89245babd34811eeb44c44ae6689dee69730c2c5e3efec101e`
- README documents: `06303dbe2fe6f3eb4cc7843570d9e2a37d9899131d644921472ae12bca4cae64`

Both models passed the existing promotion contract. Checkpoint selection was based on validation; the challenge split was held out and evaluated after selection.

### Provenance qualification

The training job checked out the correct TEMP trainer commit. The first run published non-canonical tag `byte-lm-06303dbe2fe6f3eb-69e0cf2dda4b5c89`: its publication environment still carried the prior trainer identifier and the tag does not bind the actual trainer commit. The workflow was corrected to include the trainer commit in release identity; the subsequent run is the canonical publication attempt.

This is the CPU byte n-gram baseline, not the separate causal byte Transformer. It establishes the data and evaluation pipeline, not neural-scale language generation or general semantic understanding.

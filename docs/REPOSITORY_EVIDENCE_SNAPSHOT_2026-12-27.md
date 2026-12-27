# Repository Evidence Snapshot — 2026-12-27

## 25-peer exchange epoch

- Repository: `Kier73/In-Formation-Space`
- Workflow run: [52037675736](https://github.com/Kier73/In-Formation-Space/actions/runs/52037675736)
- Source commit: `b12114aa6300ba2e28dd080264a84d962ede3f91`
- Exchange epoch: `exchange-ledger/2026/12/27/013104Z-run-52037675736-attempt-1/`
- Summary file SHA: `36d85a9dcedeb2877e6ed26413a8d114be0199ca`
- Summary digest: `6d97e798f54171ecedc1ffa5626b3dac60270e780346d693bddd91024be4f28c`

### Exchange counts

| Measure | Count |
|---|---:|
| Public peers observed | 25 |
| Unavailable peers | 0 |
| Withheld private/unknown peers | 0 |
| Directed exchanges | 600 |
| Complete inboxes | 25 |
| Structural candidates | 1,203 |
| Lexical candidates | 414 |
| Contract candidates | 142 |
| Typed claims | 521 |
| Source test evidence | 267 |
| Source invariants | 459 |
| Source operations | 1,952 |
| Schema contracts | 100 |
| Workflow pins | 32 |
| External reading assignments | 163 |

The exchange summary's claim boundary is explicit: typed README claims are textual and unverified; signatures, schemas, assertions, tests and workflow pins are static observations; contract matches and structural/lexical relations are candidates; external paper matches are retrieval leads only. None is semantic discovery or independent verification.

## 25-peer CPU byte n-gram training

- TEMP trainer commit: `03fe1e78ee8fae56014969e7d053e3d510d4e6b5`
- Input artifact digest: `8896d02b037e7d42ec7525687e3ebb1f529ec51922c9f0dc781d067f2b07910c`
- Backend: CPU
- GPU required: false
- Training job: successful
- Training artifact: `exchange-byte-lm-52037675736-1`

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
| Directed exchanges | 3 | 0.5125261734 | 0.4875203441 | ACCEPTED |
| README documents | 2 | 0.2988058165 | 0.7939152277 | ACCEPTED |

Fingerprints:

- Directed exchanges: `69e0cf2dda4b5c89245babd34811eeb44c44ae6689dee69730c2c5e3efec101e`
- README documents: `06303dbe2fe6f3eb4cc7843570d9e2a37d9899131d644921472ae12bca4cae64`

Both models passed the existing promotion contract. Checkpoint selection was based on validation; the challenge split was held out and evaluated after selection.

### Provenance qualification

The training job checked out the correct TEMP trainer commit. The first run published non-canonical tag `byte-lm-06303dbe2fe6f3eb-69e0cf2dda4b5c89`. The corrected second run published the canonical [release](https://github.com/Kier73/In-Formation-Space/releases/tag/byte-lm-03fe1e78-06303dbe2fe6f3eb-69e0cf2dda4b5c89), which binds trainer commit `03fe1e78ee8fae56014969e7d053e3d510d4e6b5` and source exchange run `52037675736`.

This is the CPU byte n-gram baseline, not the separate causal byte Transformer. It establishes the data and evaluation pipeline, not neural-scale language generation or general semantic understanding.


### Canonical model release

- Release tag: `byte-lm-03fe1e78-06303dbe2fe6f3eb-69e0cf2dda4b5c89`
- Source exchange run: `52037675736`
- Registry manifest: `model-registry-manifest.json` (2,364 bytes)
- Exchange model asset: `exchange-byte-ngram-model.json` (363,865 bytes)
- README model asset: `readme-byte-ngram-model.json` (458,052 bytes)

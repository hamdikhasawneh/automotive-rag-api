# Source documents

The application answers from five driver-assistance documents published by the vehicle manufacturers. They are **not** redistributed in this repository. Obtain them from the manufacturers' official owner-information resources and place them in `./manuals/`, or point `RAG_MANUALS_DIR` at the folder that contains them.

The registry (`manuals.json`) maps each document to the expected filename below. The filenames are the ones used during development; keep them exactly as listed, including the original spelling `Porshe Manual.pdf`.

| Registry name (`manuals.json`) | Vehicle | Expected filename | PDF pages | Size (bytes) | SHA-256 of the file used |
|---|---|---|---:|---:|---|
| Toyota Land Cruiser 2027 - Driving Support Excerpt | Toyota Land Cruiser (2027) | `Land Cruiser Manual.pdf` | 30 | 1,635,310 | `91f703426883e5ee913add8fbfbd94e3899ceaa79e58181a24277a5425f04f7d` |
| BMW Driver Assistance Guide (2024) | BMW (multi-model feature guide) | `BMW Manual.pdf` | 28 | 3,837,919 | `09c4409a5c34df67b84534ca4a86e14e366d86f0e6356212653cf3cfa900066a` |
| Ford Bronco 2024 Quick Reference Guide | Ford Bronco (2024) | `Ford Bronco Manual.pdf` | 28 | 27,315,865 | `cfc12308dad8451a4c7c240cd778b9e3bf872cf3e1c63e6297ebe7db50ec9b47` |
| Ford Mustang Mach-E 2024 Quick Reference Guide | Ford Mustang Mach-E (2024) | `Mustang Manual.pdf` | 28 | 21,094,476 | `75466d0054e0385f907082c2099ad9ae54bea578c91e3e98a40e5adc5915dbcd` |
| Porsche Cayenne Quick Start Guide | Porsche Cayenne (incl. E-Hybrid) | `Porshe Manual.pdf` | 21 | 5,232,933 | `17eede25b9d0e5a3ca739a374d950da0a677db14d1eb493a2a3e193516967076` |

Notes:

- The Toyota document is an *excerpt* of the driving-support chapter, not the full owner's manual. The BMW guide covers several models, and equipment availability varies by vehicle. The Mustang guide is for the Mach-E only.
- Direct download links were not verified for this publication, so none are given. Manufacturers reorganize their owner-information sites, and editions change.
- `python scripts/check_setup.py` compares your files with the hashes above. A different edition still works with the pipeline, but answers, page numbers and the published evaluation results may differ.

## Expected layout

```text
automotive-rag-api/
├── manuals/
│   ├── BMW Manual.pdf
│   ├── Ford Bronco Manual.pdf
│   ├── Land Cruiser Manual.pdf
│   ├── Mustang Manual.pdf
│   └── Porshe Manual.pdf
└── models/            # created by scripts/download_models.py
    ├── hub/           # MiniLM embedder, MS MARCO reranker, NLI verifier (pinned revisions)
    └── qwen2.5-3b-instruct/   # optional, for backend=huggingface
```

## Building the index

```powershell
python ingest.py        # writes results/ingestion-<timestamp>.json (597 units from the files above)
```

The embedding vectors are computed on the first application start and cached under `cache/`. Both folders are local artifacts and are ignored by Git. They contain extracted manual text.

With the exact files listed above, the corpus fingerprint is
`4d6b8d4a444292099607b9bf37c0e4d1668e3ed701a09c09bc2da29c6d741ba6`. This was verified by rebuilding the corpus in a clean copy of this repository during publication.

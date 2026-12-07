# HyBioBench Data Provenance & Licensing Summary

Code, container definitions, instructions, reference implementations, and verifiers in this repository are licensed under **Apache-2.0** (`LICENSE`).

Scientific datasets and third-party model weights are governed strictly by their respective original licenses. Tasks are grouped below by **data license** and **asset size** into three distribution tiers. Two additional Specialized-track clinical tasks reported in the technical blog—*Chest X-Ray Interpretation* and *Clinical Genetic Counseling*—are retained for internal evaluation only and are not included in this release due to third-party data access and licensing restrictions.

## 1. Included Directly in Git (4 Tasks)

Compact datasets (<25 MB) with explicit, commercially permissive open licenses (`CC-BY-4.0`, `MIT`, `CC0`) committed directly in each task directory. Asset sizes count all committed data files, including verifier truth.

| Task | Track | Asset Size | Acquisition | Source Data License |
|---|---|---|---|---|
| `bgc-identification` | core | 13.1 MB | Included in Git | CC-BY-4.0 |
| `epitope-prediction` | core | 23.0 MB | Included in Git | CC0-1.0 (RCSB PDB) / CC-BY-4.0 (SAbDab2) |
| `protein-combinatorial-epistasis-dms` | core | 16.6 MB | Included in Git | MIT (ProteinGym assays and AlphaFold2 structures); CC0-1.0 (RCSB PDB partner chains) |
| `pgx-enzyme-vus-dms` | core | 16.4 MB | Included in Git | MIT (ProteinGym assays and AlphaFold2 structures) |

## 2. Hosted on GitHub Releases `data-v1.0` via `scripts/fetch_data.py` (4 Tasks)

Larger datasets kept outside Git history and distributed as `<1.8 GiB` assets with SHA-256 checksums on GitHub Releases (`Tencent-Hunyuan/HyBioBench`, tag `data-v1.0`); model weights are fetched from their official Hugging Face repositories with pinned SHA-256 checksums. Every file delivered this way is byte-identical to the corresponding file used in the formal evaluation. Every source carries an explicit open license that permits redistribution and commercial use.

| Task | Track | Asset Size | Acquisition | Source Data License |
|---|---|---|---|---|
| `genome-amr-prediction` | core | 105.2 MB | `scripts/fetch_data.py --task genome-amr-prediction` | CC-BY-4.0 (CRyPTIC Consortium Dataset, Zenodo v3.4.1 and v1.1.1) |
| `protein-protein-interaction-prediction` | core | 20.0 MB data + 2.64 GB model weights | `scripts/fetch_data.py --task protein-protein-interaction-prediction` | CC-BY-4.0 (UniProt, IntAct, STRING); MIT (BioGRID, ESM-2 weights); MMseqs2 release 17-b804f (MIT) is fetched at Docker build time |
| `protein-complex-quality-estimation` | core | 3.93 GB | `scripts/fetch_data.py --task protein-complex-quality-estimation` | Etalab-2.0 |
| `protein-complex-quality-msa` | specialized | 7.01 GB | `scripts/fetch_data.py --task protein-complex-quality-msa` | Etalab-2.0 (MassiveFold structures and assessments); CC-BY-SA-4.0 (MSAs derived from the ColabFold UniRef30 and environmental databases) |

## 3. Built Locally from Original Sources via Per-Task Scripts (9 Tasks)

Datasets carrying non-commercial (`NC`) terms, mixed publisher licenses, third-party redistribution restrictions, or no upstream license file. Apart from the files listed in the note below, their raw measurements, sequences, structures, images, per-sample labels, and model weights are not mirrored in Git or GitHub Releases. Each task's build script fetches the data from its original source (or processes user-obtained files) and checks the result against the evaluated release.

| Task | Track | Rebuilt Size | Local Build Script | Source Data License |
|---|---|---|---|---|
| `plasmid-reconstruction-amr-localization` | core | 484.2 MB | `tasks/core/plasmid-reconstruction-amr-localization/prepare_data.py` | CC-BY-4.0 (PlasEval Zenodo record); no license file in the plasgraph2-datasets repository; Public Domain (NCBI AMRFinderPlus, US Government work); MIT (PlasBin-flow) |
| `single-cell-multiome-integration` | core | 83.2 MB | `tasks/core/single-cell-multiome-integration/prepare_data.py` | NCBI GEO GSE282266 (GEO disclaimer: NCBI places no restrictions, submitters may hold rights); associated article CC-BY-NC-ND-4.0; JASPAR CC-BY-4.0; UCSC hg38 sequence (GRCh38 assembly redistributed by UCSC; NCBI places no restrictions on GenBank data); ENCODE Blacklist v2 (GPL-3.0, Boyle-Lab/Blacklist) |
| `spatial-cell-type-annotation` | core | approx. 1.0 GB | `tasks/core/spatial-cell-type-annotation/prepare_data.py` | CC-BY-4.0 (Zhuang-ABCA-1/2); CC-BY-NC-4.0 (MERFISH-C57BL6J-638850, WMB-taxonomy); Allen Institute Terms of Use (Allen-CCF-2020) |
| `histology-wsi-expression-prediction` | core | 2.86 GB | `tasks/core/histology-wsi-expression-prediction/prepare_data.py` | CC-BY-NC-SA-4.0 (HEST-1k); Apache-2.0 (Hibou-B and timm weights) |
| `mfass-splice-disruption-prediction` | core | 6.6 MB | `tasks/core/mfass-splice-disruption-prediction/prepare_data.py` | KosuriLab/MFASS repository (no explicit OSI/CC license declared) |
| `drug-admet-molecular-modeling` | core | 6.6 MB | `tasks/core/drug-admet-molecular-modeling/prepare_data.py` | CC-BY-4.0 per TDC dataset pages (original-source license listed as Not Specified for AMES, BBB_Martins and Clearance_Microsome_AZ); Harvard Dataverse deposit doi:10.7910/DVN/21LKWG: CC0-1.0 |
| `drug-admet-llm-ranking` | specialized | 2.3 MB | `tasks/specialized/drug-admet-llm-ranking/prepare_data.py` | CC-BY-4.0 per TDC dataset pages (original-source license listed as Not Specified for AMES, BBB_Martins and Clearance_Microsome_AZ); Harvard Dataverse deposit doi:10.7910/DVN/21LKWG: CC0-1.0 |
| `protein-ligand-affinity-ranking` | specialized | 320 MB | `tasks/specialized/protein-ligand-affinity-ranking/prepare_data.py` | PDBbind+ terms of use (raw and derived data may not be redistributed) |
| `pedigree-segregation-evidence` | specialized | 125 MB | `tasks/specialized/pedigree-segregation-evidence/prepare_papers.py` | CC0-1.0 (ClinGen labels); the 60 source PDFs remain under their per-article terms (see papers_sources.tsv) |

*Note on the upstream-derived files committed for Tier 3 tasks* (none is covered by Apache-2.0; each stays under the terms of its source):

- `tasks/core/spatial-cell-type-annotation/environment/data/ontology.json` (cell-type and anatomy label vocabulary) derives from `WMB-taxonomy` (`CC-BY-NC-4.0`) and `Allen-CCF-2020` (`Allen Institute Terms of Use`); `section_spec.json` lists the 52 source section identifiers and cell counts from the Allen Brain Cell Atlas metadata.
- `tasks/core/histology-wsi-expression-prediction/tests/data/slide_meta.tsv` (anonymized slide organ, donor group and spot count) and `genes.txt` (60-gene panel) derive from HEST-1k (`CC-BY-NC-SA-4.0`); `TRUTH_SHA256.json` holds checksums only.
- `split_index.json.gz` files for `mfass-splice-disruption-prediction`, `drug-admet-molecular-modeling`, and `drug-admet-llm-ranking` hold opaque identifiers, row indices, split and batch assignments, and checksums only.
- `tasks/core/plasmid-reconstruction-amr-localization` commits `isolates.tsv` (split assignment and counts), `amr_loci.tsv` (AMR locus coordinates with AMRFinderPlus gene symbols), the AMRFinderPlus (`Public Domain`) and PlasBin-flow (`MIT`) reference files under `environment/data/ref_db/`, and `build_index.json.gz` (segment order, evaluated contigs, row order, plasmid-bin names, and the PlasEval (`CC-BY-4.0`) labels of its 51 E. coli isolates).
- `tasks/specialized/pedigree-segregation-evidence` commits ClinGen Evidence Repository (`CC0-1.0`) case metadata and labels plus bibliographic metadata for the 60 papers (`papers_sources.tsv`); the PDFs themselves are acquired locally via `prepare_papers.py`.

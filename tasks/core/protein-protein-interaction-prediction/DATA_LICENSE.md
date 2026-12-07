# Data Provenance and License Notice — `protein-protein-interaction-prediction`

The benchmark code, container definitions, instruction text, reference scripts, and verifier code in this directory are licensed under the **Apache License 2.0** (see repository root `LICENSE`).

Underlying scientific data and third-party pretrained weights are not covered by Apache-2.0 and remain subject to their respective original licenses and citation requirements below:

- **Source:** UniProt 2024_01, BioGRID 4.4.229, IntAct (2024-02-14 release), STRING v12.0 + ESM-2 weights esm2_t33_650M_UR50D and esm2_t6_8M_UR50D (Hugging Face)
- **Source URLs:** https://www.uniprot.org/; https://downloads.thebiogrid.org/BioGRID; https://www.ebi.ac.uk/intact/download; https://string-db.org/cgi/download; https://huggingface.co/biohub/esm2_t33_650M_UR50D; https://huggingface.co/biohub/esm2_t6_8M_UR50D
- **License / Terms:** CC-BY-4.0 (UniProt, IntAct, STRING); MIT (BioGRID, ESM-2 weights); MMseqs2 release 17-b804f (MIT) is fetched at Docker build time
- **Distribution:** `github_release` (20.0 MB data + 2.64 GB model weights)
- **Required Citation:** The UniProt Consortium (2023) UniProt: the Universal Protein Knowledgebase in 2023. Nucleic Acids Research 51(D1):D523-D531; Oughtred et al. (2021) The BioGRID database: A comprehensive biomedical resource of curated protein, genetic, and chemical interactions. Protein Science 30(1):187-200; del Toro et al. (2022) The IntAct database: efficient access to fine-grained molecular interaction data. Nucleic Acids Research 50(D1):D648-D653; Szklarczyk et al. (2023) The STRING database in 2023: protein-protein association networks and functional enrichment analyses for any sequenced genome of interest. Nucleic Acids Research 51(D1):D638-D646; Lin et al. (2023) Evolutionary-scale prediction of atomic-level protein structure with a language model. Science 379(6637):1123-1130; Steinegger and Soding (2017) MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. Nature Biotechnology 35:1026-1028.

If you use this task in academic or commercial work, please comply with the original data license and cite both the data source and HyBioBench.

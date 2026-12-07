# Data Provenance and License Notice — `protein-combinatorial-epistasis-dms`

The benchmark code, container definitions, instruction text, reference scripts, and verifier code in this directory are licensed under the **Apache License 2.0** (see repository root `LICENSE`).

Underlying scientific data and third-party pretrained weights are not covered by Apache-2.0 and remain subject to their respective original licenses and citation requirements below:

- **Source:** 60 multi-mutant DMS assays from ProteinGym v1.1 with the matching ProteinGym v1.1 AlphaFold2 structures; 5 structures add a binding-partner chain superimposed from an experimental RCSB PDB complex
- **Source URLs:** https://proteingym.org/; https://www.rcsb.org/
- **License / Terms:** MIT (ProteinGym assays and AlphaFold2 structures); CC0-1.0 (RCSB PDB partner chains)
- **Distribution:** `git` (16.6 MB)
- **Required Citation:** Notin et al. (2023) ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design. NeurIPS 2023 (Datasets and Benchmarks); Tsuboyama et al. (2023) Mega-scale experimental analysis of protein folding stability in biology and design. Nature 620:434-444 (47 of the 60 assays); Faure et al. (2022) Mapping the energetic and allosteric landscapes of protein binding domains. Nature 604:175-183; Weng et al. (2024) The energetic and allosteric landscape for KRAS inhibition. Nature 626:643-652; Olson et al. (2014) A Comprehensive Biophysical Description of Pairwise Epistasis throughout an Entire Protein Domain. Current Biology 24:2643-2651; Araya et al. (2012) A fundamental protein property, thermodynamic stability, revealed solely from large-scale measurements of protein function. Proceedings of the National Academy of Sciences 109:16858-16863; Berman et al. (2000) The Protein Data Bank. Nucleic Acids Research 28(1):235-242. Original publications for every assay are listed in ProteinGym reference_files/DMS_substitutions.csv.

If you use this task in academic or commercial work, please comply with the original data license and cite both the data source and HyBioBench.

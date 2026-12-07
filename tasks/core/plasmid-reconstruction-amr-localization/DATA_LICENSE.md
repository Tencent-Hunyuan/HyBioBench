# Data Provenance and License Notice — `plasmid-reconstruction-amr-localization`

The benchmark code, container definitions, instruction text, reference scripts, and verifier code in this directory are licensed under the **Apache License 2.0** (see repository root `LICENSE`).

Underlying scientific data and third-party pretrained weights are not covered by Apache-2.0 and remain subject to their respective original licenses and citation requirements below:

- **Source:** Short-read assembly graphs labeled by closed hybrid long/short-read assemblies from the plASgraph2 datasets (Sielemann et al., Front Microbiol 2023; github.com/fmfi-compbio/plasgraph2-datasets) and the PlasEval E. coli collection (Mane et al., BMC Bioinformatics 2024; Zenodo 10.5281/zenodo.13117709) + NCBI AMRFinderPlus Reference Gene Catalog + PlasBin-flow plasmid marker genes
- **Source URLs:** https://github.com/fmfi-compbio/plasgraph2-datasets; https://doi.org/10.5281/zenodo.13117709; https://ftp.ncbi.nlm.nih.gov/pathogen/Antimicrobial_resistance/AMRFinderPlus/database/; https://github.com/cchauve/PlasBin-flow
- **License / Terms:** CC-BY-4.0 (PlasEval Zenodo record); no license file in the plasgraph2-datasets repository; Public Domain (NCBI AMRFinderPlus, US Government work); MIT (PlasBin-flow)
- **Distribution:** `build_script` (484.2 MB)
- **Required Citation:** Sielemann et al. (2023) plASgraph2: using graph neural networks to detect plasmid contigs from an assembly graph. Frontiers in Microbiology 14:1267695; Mane et al. (2024) Plaseval: a framework for comparing and evaluating plasmid detection tools. BMC Bioinformatics 25:365; Feldgarden et al. (2021) AMRFinderPlus and the Reference Gene Catalog facilitate examination of the genomic links among antimicrobial resistance, stress response, and virulence. Scientific Reports 11:12728; Mane et al. (2023) PlasBin-flow: a flow-based MILP algorithm for plasmid contigs binning. Bioinformatics 39(Supplement_1):i288-i296.

If you use this task in academic or commercial work, please comply with the original data license and cite both the data source and HyBioBench.

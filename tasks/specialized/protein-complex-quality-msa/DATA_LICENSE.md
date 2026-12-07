# Data Provenance and License Notice — `protein-complex-quality-msa`

The benchmark code, container definitions, instruction text, reference scripts, and verifier code in this directory are licensed under the **Apache License 2.0** (see repository root `LICENSE`).

Underlying scientific data and third-party pretrained weights are not covered by Apache-2.0 and remain subject to their respective original licenses and citation requirements below:

- **Source:** CASP16-CAPRI MassiveFold Data (Recherche Data Gouv): all 36 multimer candidate pools (134,509 structures) with author-deposited DockQ_wave assessments + 119 A3M MSAs generated with the ColabFold MMseqs2 server
- **Source URLs:** https://entrepot.recherche.data.gouv.fr/dataverse/casp16mf; https://github.com/sokrypton/ColabFold
- **License / Terms:** Etalab-2.0 (MassiveFold structures and assessments); CC-BY-SA-4.0 (MSAs derived from the ColabFold UniRef30 and environmental databases)
- **Distribution:** `github_release` (7.01 GB)
- **Required Citation:** Raouraoua et al. (2024) MassiveFold: unveiling AlphaFold's hidden potential with optimized and parallelized massive sampling. Nature Computational Science 4:824-828; Raouraoua, Lensink and Brysbaert, CASP16-CAPRI MassiveFold Data, Recherche Data Gouv (one dataset per target, e.g. doi:10.57745/TAK1GH); Mirdita et al. (2022) ColabFold: making protein folding accessible to all. Nature Methods 19:679-682.

If you use this task in academic or commercial work, please comply with the original data license and cite both the data source and HyBioBench.

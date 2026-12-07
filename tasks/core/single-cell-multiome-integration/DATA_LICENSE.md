# Data Provenance and License Notice — `single-cell-multiome-integration`

The benchmark code, container definitions, instruction text, reference scripts, and verifier code in this directory are licensed under the **Apache License 2.0** (see repository root `LICENSE`).

Underlying scientific data and third-party pretrained weights are not covered by Apache-2.0 and remain subject to their respective original licenses and citation requirements below:

- **Source:** NCBI GEO GSE282266 (Katko et al., Cell Reports 2026), with JASPAR 2024 CORE vertebrate PFMs, the UCSC hg38 2bit genome and the ENCODE Blacklist v2 (hg38) as user-downloaded build inputs
- **Source URLs:** https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE282266; https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt; https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/; https://github.com/Boyle-Lab/Blacklist
- **License / Terms:** NCBI GEO GSE282266 (GEO disclaimer: NCBI places no restrictions, submitters may hold rights); associated article CC-BY-NC-ND-4.0; JASPAR CC-BY-4.0; UCSC hg38 sequence (GRCh38 assembly redistributed by UCSC; NCBI places no restrictions on GenBank data); ENCODE Blacklist v2 (GPL-3.0, Boyle-Lab/Blacklist)
- **Distribution:** `build_script` (83.2 MB)
- **Required Citation:** Katko et al. (2026) Gene regulatory network determinants of rapid recall in human memory CD4+ T cells. Cell Reports 45(4):117103 (GEO: GSE282266); Rauluseviciute et al. (2024) JASPAR 2024: 20th anniversary of the open-access database of transcription factor binding profiles. Nucleic Acids Research 52(D1):D174-D182; Amemiya et al. (2019) The ENCODE Blacklist: Identification of Problematic Regions of the Genome. Scientific Reports 9:9354.

If you use this task in academic or commercial work, please comply with the original data license and cite both the data source and HyBioBench.

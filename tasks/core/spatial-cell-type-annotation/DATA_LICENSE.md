# Data Provenance and License Notice — `spatial-cell-type-annotation`

The benchmark code, container definitions, instruction text, reference scripts, and verifier code in this directory are licensed under the **Apache License 2.0** (see repository root `LICENSE`).

Underlying scientific data and third-party pretrained weights are not covered by Apache-2.0 and remain subject to their respective original licenses and citation requirements below:

- **Source:** Allen Brain Cell Atlas mouse MERFISH whole-brain spatial transcriptomics: Zhuang-ABCA-1/2 (CC-BY-4.0), MERFISH-C57BL6J-638850 & WMB-taxonomy (CC-BY-NC-4.0), and Allen-CCF-2020 (Allen Institute Terms of Use)
- **Source URL:** https://alleninstitute.github.io/abc_atlas_access/intro.html
- **License / Terms:** CC-BY-4.0 (Zhuang-ABCA-1/2); CC-BY-NC-4.0 (MERFISH-C57BL6J-638850, WMB-taxonomy); Allen Institute Terms of Use (Allen-CCF-2020)
- **Distribution:** `build_script` (approx. 1.0 GB)
- **Required Citation:** Yao et al. (2023) A high-resolution transcriptomic and spatial atlas of cell types in the whole mouse brain. Nature 624:317-332; Zhang et al. (2023) Molecularly defined and spatially resolved cell atlas of the whole mouse brain. Nature 624:343-354; Wang et al. (2020) The Allen Mouse Brain Common Coordinate Framework: A 3D Reference Atlas. Cell 181(4):936-953.e20.

Note on `environment/data/ontology.json`: this committed label vocabulary is derived from `WMB-taxonomy` (`CC-BY-NC-4.0`, non-commercial) and `Allen-CCF-2020` (`Allen Institute Terms of Use`). It is not covered by Apache-2.0 and remains subject to those original non-commercial and Allen Institute terms.

If you use this task in academic or commercial work, please comply with the original data license and cite both the data source and HyBioBench.

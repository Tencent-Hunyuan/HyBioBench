# Data Provenance and License Notice — `histology-wsi-expression-prediction`

The benchmark code, container definitions, instruction text, reference scripts, and verifier code in this directory are licensed under the **Apache License 2.0** (see repository root `LICENSE`).

Underlying scientific data and third-party pretrained weights are not covered by Apache-2.0 and remain subject to their respective original licenses and citation requirements below:

- **Source:** MahmoodLab HEST-1k (58 slides) + histai/hibou-b weights + timm/resnet50.a1_in1k and timm/vit_base_patch16_224.augreg_in21k weights (Hugging Face)
- **Source URLs:** https://huggingface.co/datasets/MahmoodLab/hest; https://huggingface.co/histai/hibou-b; https://huggingface.co/timm/resnet50.a1_in1k; https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k
- **License / Terms:** CC-BY-NC-SA-4.0 (HEST-1k); Apache-2.0 (Hibou-B and timm weights)
- **Distribution:** `build_script` (2.86 GB)
- **Required Citation:** Jaume et al. (2024) HEST-1k: A Dataset for Spatial Transcriptomics and Histology Image Analysis. NeurIPS 2024 (Datasets and Benchmarks); Nechaev et al. (2024) Hibou: A Family of Foundational Vision Transformers for Pathology. arXiv:2406.05074.

If you use this task in academic or commercial work, please comply with the original data license and cite both the data source and HyBioBench.

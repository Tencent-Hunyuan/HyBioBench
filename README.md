# HyBioBench: Evaluating AI Agents on Real-World Life Science Research

<p align="center">
  <a href="https://hy.tencent.ai/research/hybiobench">Blog (EN)</a> •
  <a href="https://hy.tencent.com/research/hybiobench">Blog (ZH)</a> •
  <a href="#results">Results</a> •
  <a href="#benchmark-overview">Tasks</a> •
  <a href="#release-roadmap">Release Roadmap</a>
</p>

**HyBioBench** is an agent benchmark developed jointly by **Tencent Hy** and **Tencent AI for Life Sciences Lab** to evaluate how well frontier AI agents solve real, end-to-end life science research problems.

Biology operates across a tightly coupled hierarchy of scales—from organismal systems, organs, and tissues down to individual cells, organelles, and macromolecular assemblies. Rather than testing clean, isolated sub-problems, HyBioBench draws all **19 tasks** directly from the day-to-day research of laboratory scientists across five biological domains. Agents start from raw, noisy experimental data inside isolated scientific computing containers, choose their own methods, build and validate models, and produce final predictions under uncertainty.

---

## Benchmark Structure

HyBioBench is organized into two tracks:

- **End-to-End Research (13 tasks):** Each task mirrors a complete research project. Every task is anchored to an independent reference solution written by a domain expert. Pass thresholds sit two standard deviations below the reference mean ($R - 2\sigma$, combining multi-run reference variance and test-set resampling uncertainty); they were computed without any model outputs and frozen before the formal evaluation. A run passes only when **both the primary metric and every biological sub-metric** meet the reference bar simultaneously.
- **Specialized Tasks (6 tasks):** Targeted evaluations covering zero-shot ADMET ranking, protein–ligand pose and affinity ranking, complex quality assessment with multiple sequence alignment (MSA), pedigree co-segregation grading, clinical genetic counseling, and chest X-ray interpretation. Models are compared directly on continuous task-specific metrics alongside expert references or simple baselines where available.

---

## Results

All seven frontier models were evaluated at their highest supported reasoning effort (`high` for Hy4, `xhigh` for Qwen4-Max, and `max` for the remaining models) inside a unified **Claude Code** harness with a **1M-token context window**, running **5 independent trials per task** (665 valid runs total, 0 timeouts).

### 1. End-to-End Research (13 Tasks × 5 Runs = 65 Runs / Model)

| Rank | Model | Reasoning Effort | Single-Run Pass Rate | Passed / Valid Runs | Median API Cost / Run (USD)* |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | **GPT-6 Astra** | `max` | **78.5%** | 51 / 65 | $51.6 |
| 2 | **GPT-6.1 Sol** | `max` | **72.3%** | 47 / 65 | $12.5 |
| 3 | **Qwen4-Max** | `xhigh` | **56.9%** | 37 / 65 | $3.57 |
| 4 | **Hy4** | `high` | **50.8%** | 33 / 65 | $2.50 |
| 5 | **Kimi K3.1 Pro** | `max` | **41.5%** | 27 / 65 | $8.19 |
| 6 | **DeepSeek V4.1 Flash 1017** | `max` | **36.9%** | 24 / 65 | $0.63 |
| 6 | **GLM-5.3** | `max` | **36.9%** | 24 / 65 | $7.48 |

*\*Per-run API costs are calculated from actual token usage using official vendor list prices under a uniform steady-state prompt-caching policy. Qwen4-Max ($3.57, 56.9%), Hy4 ($2.50, 50.8%), and DeepSeek V4.1 Flash 1017 ($0.63, 36.9%) trace the Pareto frontier at lower budgets.*

### 2. Specialized Tasks (6 Tasks × 5 Runs, Mean %)

| Model | Ligand Pose & Affinity (Ref: 76.1%) | Complex Quality w/ MSA (Ref: 86.2%) | Pedigree Co-segregation | Zero-Shot ADMET SAR | Genetic Counseling (100 Q) | Chest X-Ray (12 Findings) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-6 Astra** | 78.2% | 86.7% | 85.4% | 83.0% | 93.8% | **42.3%** |
| **GPT-6.1 Sol** | 76.9% | **87.3%** | 83.7% | **83.1%** | 94.4% | 42.0% |
| **Qwen4-Max** | **79.3%** | 85.2% | **88.5%** | 81.2% | **95.0%** | 40.2% |
| **Hy4** | 76.2% | 83.7% | 75.0% | 79.8% | 92.0% | 17.4% |
| **Kimi K3.1 Pro** | 73.6% | 82.4% | 81.8% | 80.2% | 92.8% | 34.1% |
| **DeepSeek V4.1 Flash 1017** | 75.9% | 83.0% | 65.3% | 78.9% | 92.2% | 22.3% |
| **GLM-5.3** | 64.6% | 83.4% | 73.8% | 78.2% | 89.2% | 18.1% |

---

## Benchmark Overview

All 19 tasks span five core life science domains and diverse modalities—including sequences, 3D structures, single-cell and spatial transcriptomics, whole-slide histopathology, medical imaging, and clinical literature.

| Domain | Tasks | Track Breakdown |
| :--- | :---: | :--- |
| **Microbiology & Genomics** | 3 | **End-to-End (3):** Anti-tuberculosis drug MIC prediction; plasmid reconstruction and AMR localization; biosynthetic gene cluster (BGC) identification |
| **Single-Cell & Spatial Omics** | 3 | **End-to-End (3):** Single-cell multiome chromatin accessibility; mouse brain spatial transcriptomics annotation; whole-slide histopathology spatial expression |
| **Protein Structure & Interactions** | 5 | **End-to-End (4):** Antibody epitope prediction; protein complex quality assessment; proteome-wide physical interaction prediction; double-mutant combinatorial epistasis<br>**Specialized (1):** Protein complex quality assessment (with MSA) |
| **Genetic Variants & Clinical Medicine** | 5 | **End-to-End (2):** Exon splicing disruption; drug-metabolizing enzyme variant effects<br>**Specialized (3):** Pedigree co-segregation grading; clinical genetic counseling *(internal only)*; chest X-ray interpretation *(internal only)* |
| **Drug & Small-Molecule Modeling** | 3 | **End-to-End (1):** Five-endpoint ADMET modeling<br>**Specialized (2):** Protein–ligand pose and affinity ranking; zero-shot ADMET ranking |

---

## Evaluation Protocol

- **Generous Isolated Compute:** Each task runs in a containerized environment with an 8-hour time limit, dedicated CPU and memory, on-demand GPUs where required, and standard scientific Python libraries. External internet access is disabled; 15 tasks allow read-only package installation from PyPI (`pypi.org`, `files.pythonhosted.org`), while `drug-admet-llm-ranking`, `protein-complex-quality-msa`, and all 17 verifiers run strictly with `no-network` (see each task's `task.toml`).
- **Containerized Format:** All tasks are packaged in the open-source Harbor format (`schema_version = "1.4"`).
- **Public Release:** Instructions use public PyPI for package installation and describe GPU requirements without naming a specific model.

---

## Repository Structure & Quick Start

This repository ships **17 open-reproducible Harbor tasks** under `tasks/core/` (all 13 End-to-End Research tasks) and `tasks/specialized/` (4 Specialized tasks), together with their Dockerfiles, reference implementations (`solution/`), and verifiers (`tests/`). Two additional Specialized-track clinical tasks reported in the technical blog—*Chest X-Ray Interpretation* and *Clinical Genetic Counseling*—are retained for internal evaluation only due to third-party data access and licensing restrictions.

Dockerfiles do not download datasets during image builds; prepare task data locally first according to its distribution tier (full table in [`DATA_LICENSES.md`](DATA_LICENSES.md)):

1. **Direct in Git (4 tasks):** `bgc-identification`, `epitope-prediction`, `protein-combinatorial-epistasis-dms`, and `pgx-enzyme-vus-dms` include compact open-licensed inputs directly under `environment/`.
2. **GitHub Releases (`data-v1.0`, 4 tasks):** Large datasets (`genome-amr-prediction`, `protein-protein-interaction-prediction`, `protein-complex-quality-estimation`, `protein-complex-quality-msa`) are fetched and SHA-256 verified with Python's standard library:

```bash
python3 scripts/fetch_data.py --list
python3 scripts/fetch_data.py --task genome-amr-prediction
```

3. **Local Build Scripts (9 tasks):** Datasets with non-commercial terms, redistribution restrictions, or no upstream license file are not hosted in Git or GitHub Releases. Run each task's local script (`prepare_data.py` or `prepare_papers.py`) to download directly from the original data source or process user-obtained files (see each task's `README.md` and `DATA_LICENSE.md`).

---

## Release Roadmap

We are releasing HyBioBench in stages to support a transparent and reproducible life science evaluation community:

- [x] **Technical Blog & Evaluation Results:** Benchmark methodology, 7-model evaluation results, case studies, and capability analysis ([EN](https://hy.tencent.ai/research/hybiobench) / [ZH](https://hy.tencent.com/research/hybiobench)).
- [x] **Task Definitions, Grading Code & Runtime Environments:** Open-source Harbor task packages, Dockerfiles, reference solutions, and verifier scripts (`tasks/core/` and `tasks/specialized/`).
- [x] **Data Acquisition & Build Scripts:** GitHub Releases fetcher (`scripts/fetch_data.py`) for large openly licensed datasets and per-task local build scripts for source-built datasets (`DATA_LICENSES.md`).

---

## Contributors

HyBioBench is developed jointly by **Tencent Hy** and **Tencent AI for Life Sciences Lab**. Per-task authorship for the 17 open tasks is recorded in each task's `task.toml`. Across all 19 benchmark tasks—including the two Specialized-track clinical tasks retained for internal evaluation only (*Chest X-Ray Interpretation* by Yu Zhao and Chixiang Lu, and *Clinical Genetic Counseling* by Biaobin Jiang and Kun Xie)—the contributors are (listed alphabetically):

Huaxian Jia, Biaobin Jiang, Houtim Lai, Ziqi Liu, Chixiang Lu, Tianxu Lv, Jie Ren, Zhenchao Tang, Fang Wang, Zihan Wu, Kun Xie, Shaoyong Xu, Ziyi Yang, Geyan Ye, Xian Yu, Zhenyi Zhang, Yu Zhao.

---

## Citation

If you find HyBioBench helpful in your research, please cite our technical blog:

```bibtex
@misc{hybiobench2026,
  title  = {HyBioBench: Evaluating AI Agents on Real-World Life Science Research},
  author = {{Tencent Hy} and {Tencent AI for Life Sciences Lab}},
  year   = {2026},
  url    = {https://hy.tencent.ai/research/hybiobench}
}
```

---

## License

Code, container definitions, instructions, reference implementations, and verifiers in this repository are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). All underlying third-party scientific datasets and pretrained weights remain governed by their respective original licenses and data use agreements (see [`DATA_LICENSES.md`](DATA_LICENSES.md) and each task's `DATA_LICENSE.md`).

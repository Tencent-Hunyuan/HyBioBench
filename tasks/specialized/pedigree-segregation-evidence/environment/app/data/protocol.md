# Clinical pedigree co-segregation protocol (v0)

## Scientific object

Each row identifies one real clinical paper, variant, disease, and inheritance context. The supplied PDF is the observation: family diagrams, captions, tables, genotype descriptions, phenotype descriptions, and follow-up text may all be needed. The public labels are external ClinGen/eRepo-derived evidence annotations associated with the same variant–paper record; they are not author-generated synthetic family outcomes.

The task is an AI literature review, not a clinical diagnosis. A prediction must be based on the supplied paper and the stated metadata only. Do not use the web, other papers, the verifier, or identifiers as an answer table.

## Output files

Write `/app/results/answers.json`: one answer for every input `case_id`, with `schema_version: "1.0"`. IDs must occur exactly once in `answers`. An optional `review.json` ledger is accepted by `/app/schema_check.py` if present, but is not required or scored.

### Answer row

```json
{
  "case_id": "case-...",
  "PP1": {"status": "met", "strength": "Supporting", "code": "PP1"},
  "BS4": {"status": "insufficient_information", "strength": null, "code": null},
  "affected_family": 1,
  "segregated_count": 3,
  "informative_segregations": 3,
  "informative_meioses": 2
}
```

Decision statuses are `met`, `not_met`, `insufficient_information`, and `conflicting_evidence`. If `status` is `met`, strength is one of `Supporting`, `Moderate`, or `Strong`. Codes are:

- PP1: `PP1`, `PP1_Moderate`, `PP1_Strong`;
- BS4: `BS4_Supporting`, `BS4_Moderate`, `BS4`.

For every non-`met` decision, both `strength` and `code` must be `null`. Because a single variant-paper record cannot simultaneously satisfy positive co-segregation (`PP1`) and non-segregation (`BS4`) as net criterion outcomes, `PP1` and `BS4` may not both have `status == "met"` on the same `case_id` (use `"conflicting_evidence"` when family evidence genuinely conflicts).

The four count fields are non-negative integers or `null`. Use `null` when the paper does not support a defensible count. Do not treat the number of shaded symbols, people mentioned in a review sentence, or repeated transmissions of the same individual as independent meioses. In autosomal-recessive families, a healthy heterozygote is not a BS4 observation.

### Review row

A review row contains:

- `case_id`, non-empty `summary`, and `manual_verification: false`;
- string lists `figures` and `limitations`;
- object lists `individuals`, `families`, and `events` (empty lists are allowed when the mapping cannot be established safely);
- a non-empty `sources` list.

Every source has unique `source_id`, integer `pdf_page` within the supplied PDF, non-empty `location`, and a short `quote` or faithful visual/text observation. A source is an anchor for the review, not a substitute for explaining uncertainty.

## Evidence interpretation

Read the inheritance model before counting. Distinguish:

1. a person with a phenotype from a person with a tested target genotype;
2. the same individual repeated in a figure, table, and prose;
3. an affected relative from an independent informative transmission;
4. a compound-heterozygous or homozygous recessive observation from a single-allele carrier;
5. an age-limited unaffected observation from a reliable BS4 discordance.

For PP1, record the target-variant genotype–phenotype observations that the paper actually supports and report the evidence strength specified for that gene by the ClinGen Variant Curation Expert Panel (VCEP) table below. For BS4, require a credible phenotype–genotype discordance under the stated inheritance model and account for phenocopy, age, reduced penetrance, a second allele, and assay limitations. Each record was selected because the external expert panel applied PP1 or BS4 solely on the basis of this supplied paper's family evidence (records relying on unpublished clinical-laboratory families or cohort-only tables without variant-level segregation have been excluded); report the criterion and the strength supported by the family evidence in this paper.

### ClinGen VCEP Gene-Specific Segregation Thresholds

Different ClinGen Variant Curation Expert Panels define distinct informative-meiosis / affected-segregation cutoffs for `PP1` (`Supporting`), `PP1_Moderate`, and `PP1_Strong`. Apply the gene-specific specification below after counting the target variant's informative transmissions or affected segregations in the supplied paper:

| Gene(s) | Inheritance / VCEP | `PP1` (`Supporting`) | `PP1_Moderate` | `PP1_Strong` |
|---|---|---|---|---|
| `GCK`, `HNF1A`, `HNF4A` | AD / Semidominant (Monogenic Diabetes VCEP) | `3` informative meioses in `>= 1` family | `4` informative meioses in `>= 1` family | `>= 5` informative meioses in `>= 1` family |
| `RPGR` | X-linked (X-linked IRD VCEP *RPGR* v1.0.0) | `1–2` affected meioses (e.g., affected mother and son, or `2` affected meioses in `1` family) | `>= 3` affected meioses in `1` family (single-family segregations cap at `Moderate` under *RPGR* v1.0.0) | Requires multi-family segregation meeting VCEP Strong criteria |
| `RS1` | X-linked (X-linked IRD VCEP *RS1* v1.0.0) | `1` informative meiosis | `2` informative meioses | `>= 3` informative meioses in `>= 1` family |
| `MYOC` | AD (Glaucoma VCEP *MYOC*) | `3–4` informative meioses | `>= 5` meioses in `1` family (or `5–6` across families; single-family segregations cap at `Moderate`) | `>= 7` informative meioses across `> 1` family |
| `CYP1B1` | AR (Glaucoma VCEP *CYP1B1*) | `1` affected segregation beyond proband | `2` affected segregations | `>= 3` affected segregations |
| `ABCA4`, `GUCY2D`, `RPE65`, `CEP290` | AR (LCA / eoRD & *ABCA4* VCEPs) | Proband plus `1` similarly affected homozygote/compound-het relative (or equivalent unaffected-sibling segregation) | Proband plus `2` similarly affected relatives | `>= 3` additional affected relatives / multi-family segregation |
| `USH2A`, `GJB2`, `MYO7A` | AR (Hearing Loss VCEP) | `1` additional affected relative (or `2` affected members total in `1` family) | `2` additional affected relatives (or `1` additional affected + multiple unaffected non-biallelic siblings) | Multi-family segregation or extensive affected + unaffected sibling cosegregation |
| `CAPN3` | AR (LGMD VCEP) | `1` additional affected sibling (`2` affected family members in `1` family) | `2` additional affected siblings | `>= 3` additional affected relatives |
| `RYR1` | AD (Malignant Hyperthermia VCEP) | `3–4` informative meioses | `5–6` informative meioses | `>= 7` informative meioses / segregating affected relatives |
| `PIK3R1` | AD (Antibody Deficiencies VCEP) | `>= 1` affected meiosis (`1` affected transmission) | `2–3` affected meioses | `>= 4` affected meioses |
| `MT-TA`, `MT-ATP6` | Mitochondrial (Mitochondrial VCEP) | Quantitative heteroplasmy segregates with disease status across maternal relatives (`1–3` informative maternal relatives or age-limited unaffected relatives with substantially lower heteroplasmy) | `>= 4` informative maternal relatives across multiple branches | Extensive multi-family / multi-branch heteroplasmy segregation |
| `APC`, `TP53`, `DICER1`, `VWF`, `FOXN1`, `BRCA2` | AD / AR calibration genes | `3–4` informative meioses in `1` family (`TP53`, `DICER1`, `VWF`) | `5–7` informative meioses / affected heterozygotes in `1` family (`APC`, `FOXN1`) | Multi-family segregation or calibrated Bayes LR `>= 18.7` (`BRCA2`) |

For `BS4` (`Strong`, code `BS4`), require clear non-segregation (such as an affected family member with confirmed absence of the familial disease variant and no phenocopy explanation under the stated disease model, e.g. `GCK` MODY).

The metric does not reward invented counts or citations. External labels are only used for the separately held-out criterion score; count fields are additionally evaluated when the external source record contains an explicit count or lower bound. The source annotation is not a claim that every paper-level fact was independently adjudicated.

## Evaluation

The verifier scores only hidden cases selected by complete leakage groups. Unannotated criteria are not treated as negative truth. `macro_f1` is the macro F1 over externally annotated criterion-strength classes (for example `PP1_Moderate`). It is reported together with:

- `joint_accuracy`, the fraction of hidden cases for which all annotated criteria are correct;
- `balanced_accuracy`, `macro_precision`, and `macro_recall`;
- `count_score`, the mean score for externally annotated informative-meiosis counts, when a count is available.

The verifier writes `grade_report.json` and a continuous primary `reward.txt` in `/logs/verifier`. There is no hidden binary pass/fail subgate.

## Boundary

The paper PDFs and the public labeled examples are the only task data. General clinical-genetics knowledge, PDF parsing, image rendering, finite-state counting, and ordinary statistical calibration are allowed. This benchmark is not a validated diagnostic tool and does not establish clinical suitability of an AI review.

# ClinicalUNER v1.1: Urdu clinical named entity recognition

ClinicalUNER is a corpus of Urdu health text annotated with 14 clinical entity types in BIOES format. It comes with fixed training, validation and test splits and baseline code.

**Paper:** S. Mahar, Alia, G. Arain, "ClinicalUNER: A Benchmark Dataset for Clinical Named Entity Recognition in Urdu", *International Journal of Innovations in Science & Technology (IJIST)*, 2026.

## Files

| File | Content |
|---|---|
| `ClinicalUNER_v1.1_full.conll` | The full corpus: 1,874 segments, 159,773 tokens and 10,109 entities. Each line holds a token and its tag, separated by a tab. Segments are separated by blank lines. |
| `train.conll`, `dev.conll`, `test.conll` | The official split (group-level, seed 1). |
| `split_assignment.csv` | One row per segment: `seg_id`, `group`, `source`, token and entity counts, `source_url` and `publication_date` for news segments, and the train/dev/test assignment in the five splits (`split_seed1` … `split_seed5`). |
| `audit_flagged_mentions.csv` | 163 mentions flagged by an automatic audit as likely annotation errors. They are unchanged in v1.1. |
| `iaa/` | The agreement study: the 100-segment sample and its segment IDs, both annotators' independent re-annotation of segments 1–63 (`annotator_A.conll`, `annotator_B.conll`), the scoring script `iaa_agreement.py` and a README with the results. |
| `scripts/run_benchmark.py` | CRF, linear SVM and BiLSTM baselines. Run it as `python run_benchmark.py CRF 1`. |
| `scripts/*.py` | The scripts that built v1.1 from the raw files: source matching, masking, punctuation splitting, statistics, leakage diagnostics and analysis. |
| `ClinicalUNER_v1.1_XLMR_colab.ipynb` | XLM-RoBERTa on the five splits. Run it on a Colab T4 GPU. |

## Datasheet (after Gebru et al., 2021)

**Motivation.** The corpus was created as a public benchmark for clinical NER in Urdu, a language with almost no labelled clinical data.

**Composition.**
| Source | Segments | Groups* | Tokens | % Tokens | Entities | Collected |
|---|---:|---:|---:|---:|---:|---|
| Clinic patient-education pages (Apollo Clinic, Urdu [35]) | 1,334 | 67 | 131,667 | 82.4 | 8,615 | Aug–Oct 2026 |
| Health news: Samaa TV [54] (30 articles) | 81 | 30 | 6,869 | 4.3 | 333 | Aug–Oct 2026 |
| Health news: Mashriq TV [55] (30 articles) | 73 | 30 | 6,380 | 4.0 | 417 | Aug–Oct 2026 |
| Health news: Hum News [56] (30 articles) | 100 | 30 | 9,381 | 5.9 | 311 | Aug–Oct 2026 |
| Clinical history-taking notes (Scribd [36–38]) | 286 | 31 | 5,476 | 3.4 | 433 | Aug–Oct 2026 |
| **Total** | **1,874** | **188** | **159,773** | **100** | **10,109** | — |

**Collection.**
- **Collection period:** August–October 2026.
- **Selection criteria:** Pages written in Urdu script, publicly accessible, and describing diseases, symptoms, tests, medicines or procedures. Advertisements, navigation text, non-Urdu text and duplicates were excluded.

**Preprocessing.**
- Arabic-variant letters were mapped to their Urdu forms.
- Zero-width characters were removed.
- Diacritics were kept.
- Tokens are separated by whitespace. Trailing Urdu punctuation is split off into its own token, labelled O, or I- when it falls inside an entity.
- Personal names of private persons were masked as `[NAME]` (one guide author; 23 name tokens in news).
- See the paper, Table 3.

**Annotation.**
- **Annotators:** Two annotators labelled disjoint portions of the corpus using Doccano, following the annotation guidelines described in the paper (Table 4).
- **Agreement:** Two independent annotations were performed on 63 sample segments (4,929 tokens), yielding Cohen's κ = 0.80 and entity-level F1 = 0.72. Disagreements were subsequently discussed, and the annotation guidelines were clarified. The released agreement files contain the original independent annotations before the discussion and reconciliation.

**Splits.**
- **Grouping:** Segments are grouped into blocks of at most 20 consecutive segments from one source. Each news article is one group. All constructed sentences that share a template form one group.
- **Assignment:** Whole groups go to train (70% of tokens), dev (15%) or test (15%).
- **Seeds:** There are five seeds. Seed 1 is the official split.

**Intended use.** Research on Urdu clinical and consumer-health NER.

**Not intended for:**
- Clinical decision making.
- Inference about real patients.

**Known limitations:**
- Most of the text comes from one clinic network’s website and reads like translated consumer-health text; news adds a smaller second register.
- Lab_test and Lab_value come partly from the constructed sentences.
- The main corpus is single-annotated.
- 1.7% of mentions are flagged as likely errors (see `audit_flagged_mentions.csv`).

**Licence.**
- **Annotations and code:** CC BY-NC 4.0.
- **Source texts:** Copyright stays with their owners. The texts are included as short segments for non-commercial research. Rights holders can request removal by opening an issue. Removed text will be replaced by its source URL and offsets.
- **Use:** All texts were publicly accessible on the web. They are used only for non-commercial academic research.

**Contact.** maharsanaullah40@gmail.com

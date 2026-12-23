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

| Source | Segments | Tokens | Entities |
|---|---|---|---|
| Clinic patient-education pages (Apollo Clinic “Health Tips”, Urdu; https://www.apolloclinic.com/ur/health-tips) | 1,334 | 131,667 | 8,615 |
| Health news: Samaa TV (30 articles) | 81 | 6,869 | 333 |
| Health news: Mashriq TV (30 articles) | 73 | 6,380 | 417 |
| Health news: Hum News (30 articles) | 100 | 9,381 | 311 |
| Clinical history-taking teaching notes (three Scribd documents) | 207 | 3,865 | 209 |
| Constructed laboratory-report sentences (20 templates, written by the authors) | 79 | 1,611 | 224 |

- **Patient data:** None. The corpus contains no patient records. The constructed sentences are fictional. Names of private persons in news articles are masked as `[NAME]`.
- **Segments:** Long passages were cut into segments of about 120 whitespace tokens. Segments are not sentences.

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
- **Annotators:** Two annotators labelled disjoint parts of the corpus in Doccano, following the guidelines in the paper (Table 4).
- **Agreement:** Two independent annotations of 63 sample segments (4,929 tokens): Cohen's κ = 0.80, entity F1 = 0.72. The disagreements were discussed afterwards and the guidelines were clarified; the released agreement files are the independent annotations before that discussion.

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

# Inter-annotator agreement sample

## Files

| File | What it holds |
|---|---|
| `IAA_sample_100_segments.txt` | The stratified random sample of 100 segments (seed 2026), one segment per line |
| `IAA_sample_segment_ids.txt` | The corpus segment IDs of these 100 segments, in the same order |
| `annotator_A.conll`, `annotator_B.conll` | Independent re-annotation by the two annotators: segments 1–63 of the sample, in BIOES format, one token per line, with a blank line between segments |
| `iaa_agreement.py` | The scoring script |

## How the sample was labelled

Both annotators labelled the first 63 segments of the sample, in file order, from token-only CoNLL templates. The file order is by segment ID and has nothing to do with content. Each annotator worked alone and did not see the other annotator's labels or the released labels.

After agreement was computed, the annotators discussed the disagreements in the sample and clarified the annotation guidelines accordingly. The two files here are the independent annotations made before that discussion, so they reproduce the reported κ exactly; the discussion did not change the released corpus labels.

## Tokens that were compared

- **Glued tokens:** Five tokens in the template were glued together, for example `درد،بخاراور`. Both annotators split them in the same way, so the two files match there.
- **Excluded span:** Annotator B deleted one 13-token span. The script excludes it, so 4,929 tokens are compared.

## Run

```
python iaa_agreement.py annotator_A.conll annotator_B.conll
```

## Results

| Measure | Value |
|---|---|
| Token-level Cohen's κ (14 types + O) | 0.800 |
| Observed agreement | 0.958 |
| κ on tokens labelled by either annotator (630 tokens) | 0.602 |
| Entity F1, strict (exact span and type) | 0.717 (238 matches; 337 vs 327 entities) |
| Entity F1, relaxed (overlap and same type) | 0.758 |
| Span F1, ignoring type | 0.789 |

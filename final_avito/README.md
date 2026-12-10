# AVITO final project handoff

This branch contains the candidate generator, development controls, and submission-format check for AIIA. The candidate method under consideration keeps the most recent distinct Buy assets in the first slots. Item-item cosine on pre-cutoff co-buyers orders the remaining candidates. A reranker can change the open slots while keeping the fixed pool, its initial order, and the locked prefix.

## Setup

Use Python 3.11 and `PYTHONHASHSEED=0` for the classical path. Extract the instructor's `FAR_Trans_AVITO_Final.zip` to `final_avito/package/`. The expected paths include `final_avito/package/FAR_Trans_AVITO_Final/protocol.json` and `users.txt`. Point `DATA` at the directory containing the original four FAR-Trans CSVs.

```sh
DATA=/absolute/path/to/FAR-Trans
PY=python3.11
export PYTHONHASHSEED=0
$PY final_avito/src/validate_predictions.py --data-dir "$DATA"
```

The format checker verifies the four source hashes, official user hash, warm-user membership and eligible asset count. It loads history with a zero-day label window. When given a prediction file, it calls the instructor's unchanged CSV validator.

## Development

```sh
$PY final_avito/src/development.py --data-dir "$DATA" --output-dir final_avito/outputs/dev
$PY final_avito/src/fill_pipeline.py prepare --data-dir "$DATA" \
  --dev-sample july_holdout \
  --dev-candidate-pools final_avito/outputs/dev/july_holdout/candidate_pools.csv \
  --output-dir final_avito/outputs/fill_july
```

Development compares four instructor baselines, item-item CF, a shrunk directional co-buy rule, and three recency-first fills. June reproduces the 100 teaching users. July selects 500 different warm users by a fixed SHA-256 order and uses a 60-day window ending before the final cutoff. Both exclude the official users. See `configs/development.json`. Saved development aggregates are under `results/`. The instructor CBF can change close ties across Python versions, so use the same frozen candidate order for any comparison.

The prepared `inputs.jsonl` contains one row per user. `candidates` is the ordered Top-50. `prefix` is the locked front, `slots` is the number of places to fill, and `alias_to_isin` maps aliases for the remaining candidates. The classical control is `candidates[:10]`. Keep the prefix fixed, choose exactly `slots` distinct candidates from the tail, and score both final Top-10 lists on the same users and labels. When no slots are open, serve the control without an LLM call. When an LLM answer is invalid, serve the complete control list and record the error.

The optional local Qwen Ranker reuses the HW8 GGUF file, checksum, settings and Metal worker. It is a separate experimental ranker from the instructor's Qwen3-1.7B reference. Set up the HW8 runtime and model as described in `session2/README.md`.

```sh
session2/.venv/bin/python final_avito/src/fill_pipeline.py serve \
  --data-dir "$DATA" --inputs final_avito/outputs/fill_july/inputs.jsonl \
  --mode qwen --output-dir final_avito/outputs/qwen_dev
```

A teammate can use a different model with the same inputs. Export a single-method CSV with `method,user_id,rank,ISIN` and run `src/compare_fill.py` with `--data-dir`, `--inputs`, `--predictions` and a fresh `--output` JSON path. It checks the complete cohort, exact locked prefix and allowed candidates before computing paired development scores. Record fallbacks and model runtime alongside that CSV.

## Final run and validation

Choose the final method using development evidence. Generate official inputs strictly before the September cutoff, then use the frozen method:

```sh
$PY final_avito/src/fill_pipeline.py prepare --data-dir "$DATA" \
  --output-dir final_avito/outputs/official_inputs
$PY final_avito/src/fill_pipeline.py serve --data-dir "$DATA" \
  --inputs final_avito/outputs/official_inputs/inputs.jsonl \
  --mode classical --output-dir final_avito/outputs/final_candidate
$PY final_avito/src/validate_predictions.py --data-dir "$DATA" \
  --predictions final_avito/outputs/final_candidate/predictions.csv
```

The example above serves the classical matched control. Use `--mode qwen` with the HW8 inference Python for the local Qwen variant if the team chooses it. For another ranker, export one complete CSV based on the same frozen inputs and run the validator.

Run the supplied four classical baselines, cached Encoder and supplied Ranker using the exact commands in `AVITO_Final_Defence_Instructions.md`. The supplied Ranker run is complete and verified. See the [Ranker audit](results/final_submission/supplied_ranker_audit.json) for the official evaluation and fallback counts. Run the instructor's `avito_final_evaluate.py` on the selected final CSV after the method is fixed. Keep its metric output and the exact CSV hash for the paper.

Raw sources, user files, per-user candidates and predictions, prompts, generated responses, model weights and local environments stay out of the public repo. Submit the final CSV through SmartLMS together with the team paper and reproducible code reference.

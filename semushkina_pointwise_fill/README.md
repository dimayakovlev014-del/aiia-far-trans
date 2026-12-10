# Semushkina: pointwise fill, July development holdout

Contribution to the FAR-Trans team comparison. Behavior-only HW3 pointwise Qwen reranks only the open positions of Dima's frozen Latest Buy + item-CF Top-50. Investor profiles are excluded. The locked prefix stays at exactly the same positions. This is one completed 500-user development experiment.

| nDCG@10 | Frozen control | Pointwise fill | Difference |
|---|---:|---:|---:|
| All 500 | 0.07619220270519682 | 0.07470748750355177 | -0.0014847152016450454 |
| Nonempty truth, 73 | 0.5218644020903892 | 0.511695119887341 | -0.010169282203048247 |

**The reranker did not improve the control (approximately 0.0762).** All 464 open-user lists changed; 1 user improved and 5 worsened. Empty truth contributes zero. This single dev comparison does not establish significance or select the team's final method.

`results.json` combines exact metrics, input/prediction hashes, model revision, parameters, timing and fallback counts. `compare_fill.json` is the unchanged team evaluator output. There are 22,001 saved pair scores, 464 scored users, 36 skipped users and 0 fallbacks. The separate predictions.csv has exactly 5,000 data rows and SHA256 `b57c1d4b3e27253de1b4a010dc3640046f00f0dee009d5df274790b0d26b8ad4`.

Input SHA256: `3c02fcd1c56de71f7dfca9c1048af5cc8b3a6801e426ae80385382fe928db65b`.
Window: [2021-07-01, 2021-08-30). Source hashes for all four required CSVs matched the input manifest. The original upstream candidate-pool CSV was not supplied; its own manifest hash could not be rechecked, while the actual ordered JSONL and its exact control were verified.

## Model and adaptation

- `Qwen/Qwen3-Reranker-0.6B`, revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`.
- MPS, float16, eager attention, batch 10, max_length 768, seed 42, threads 4. Actual full prompts: 281–526 tokens, no truncation.
- Reused HW3's literal Qwen system/assistant wrapper, compact pointwise Query/Document pattern, top-5 purchase history, last-3 buys and raw `logit(yes) - logit(no)`. Exact ties retain frozen pool order.
- HW3 source branch resolved to `e42d7b38a9c5a840419a302a1a63935c497ee839`. Its local HW2 dependencies were unavailable for the team cohort, so preparation was adapted to team retained Buy events and as-of eligible asset metadata, strictly before cutoff.
- Replaced CBF Top-10 with the supplied fixed Top-50 tail. Candidate initial rank, attributes and distinct buyers are checked against the supplied payload; no unavailable CBF score is invented. Added purchase attributes, locked aliases and open slots to the query. A common opaque alias namespace links history and candidates.
- No investor segment, risk or capacity fields are supplied. The generic HW3 instruction's reference to any supplied profile remains, but no profile is supplied.
- Data preparation calls the team loader with horizon=0; evaluation labels are read only after ranking. For slots=0, return the original Top-10. Local nonfinite scores record a fallback reason; systemic/device failures stop execution.

MPS SDPA returned NaN in the initial numerical preflight (float16 and bfloat16). Eager/float16 was verified before the successful smoke and full run. No metric-driven parameter search was performed.

Measured preparation: 4.512424833 s. Setup/adaptation/smoke elapsed: 460.55134201049805 s. Successful inference including reused smoke: 7645.544728833992 s (127.43 minutes). Full invocation wall time excluding the earlier reused smoke: 7635.837717916 s. Inference timing excludes loading, tokenization, disk commits and failed numerical preflight. The 3-user smoke saved 146 scores in 30.069169873 s; its shorter histories underestimated full runtime.

## Reproduction

Run from this directory. The team snapshot is deliberately isolated at the measured commit, even if the repository's main branch differs. Supply the original three archives separately; dataset, prompts, CSV and checkpoint are not committed.

```sh
python3 bootstrap.py --archives-dir /path/to/archives
python3 -m venv work/venv
work/venv/bin/python -m pip install -r requirements.lock.txt
HF_HUB_DISABLE_XET=1 work/venv/bin/python download_model.py
python3 prepare_control.py
python3 work/repo/final_avito/src/compare_fill.py --data-dir work/FAR-Trans --inputs work/fill_july/inputs.jsonl --predictions work/control.csv --output outputs/control_compare.json
PYTHONDONTWRITEBYTECODE=1 work/venv/bin/python reproduce_recovery.py
PYTHONDONTWRITEBYTECODE=1 work/venv/bin/python -u run.py --phase full
PYTHONDONTWRITEBYTECODE=1 work/venv/bin/python verify.py final
python3 work/repo/final_avito/src/compare_fill.py --data-dir work/FAR-Trans --inputs work/fill_july/inputs.jsonl --predictions outputs/predictions.csv --output outputs/compare_fill.json
```

Run MPS commands in a regular local Terminal; the OS sandbox reports MPS unavailable. No CPU substitution is performed. CUDA requires an explicit config change and a fresh compatible run. The evaluator refuses to overwrite an existing JSON; use a new output name when verifying again.

The recovery harness executes `work/venv/bin/python -u run.py --phase smoke`, kills it after the first durable batch, restarts the identical command, and verifies that saved pairs are skipped. The measured smoke recovered 10 already saved pairs after SIGKILL. It also checked interrupted-transaction rollback on a DB copy, stable ties, CSV/prefix preservation and rejection of changed input/revision/settings. Measured evidence is in `measured_smoke.json` and `measured_recovery_verified.json`; these are distinct from fresh runtime gate files.

Checkpoint: `checkpoints/pointwise.sqlite`. Every batch commits scores keyed by user_id and ISIN in one SQLite transaction with WAL + synchronous=FULL. Only committed rows count toward progress. Resume checks input/manifest hashes, exact model files/revision, config, code, request hashes and runtime versions, then scores only missing pairs. Restart the same `run.py --phase full` command after interruption. Do not edit code or config mid-run.

The published code only relocates paths from the original Codex workspace into this standalone repository directory. Scoring and prompt construction are unchanged; `packaging_validation.json` checks the full request digest against the measured checkpoint. Since source hashes are part of checkpoint compatibility, the published layout deliberately uses a fresh checkpoint rather than pretending it is the original measured source file. `results.json` retains the measured source hash and describes this relocation.

No official 1,000-user run, final-method selection or merge is included.

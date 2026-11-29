# Evaluation kit

Five scripts turn one pipeline run into judged numbers:

| Step | Script | Calls | Reads | Writes |
|---|---|---|---|---|
| Export | `scripts/export_run.py` | Neo4j, read only | a run folder and the graph | CSV files, copied run files, `summary.txt` |
| Sample | `scripts/sample_eval.py` | none | an export, or a replay file | blinded files, key files, `sample_manifest.json` |
| Replay | `scripts/replay_pairs.py` | Azure OpenAI | `compared_pairs.jsonl` or a pair key file | `runs/<run_id>/replay_<label>.jsonl` |
| Score | `scripts/score_eval.py` | none | key files and label files | one markdown report |
| Baseline | `scripts/dev_keys.py` | none | a dev edge set | blinded edges, key file, `sample_manifest.json` |

Shared code lives in `src/eval/` (`files.py`, `export.py`, `sampling.py`, `labels.py`,
`stats.py`). Nothing in the kit changes an agent, a prompt or the pipeline. Only the replay
makes model calls, and only `export_run.py` reads Neo4j.

## Command sequence

Commands are shown for PowerShell with `.venv-win` active (`.venv-win\Scripts\Activate.ps1`);
the Bash form differs only in how environment variables are set (shown for the replay).
Keep every evaluation folder under `runs/eval/` so it stays gitignored and outside the run
folders the dev scripts scan.

1. Clear the graph, so the run and the graph hold the same papers:

   ```powershell
   python scripts/db_clear.py
   ```

2. Run the app with a label and upload the papers. The run folder is `runs/<run_id>/`, with
   `<run_id>` ending in the label. Run the Gap Finder if questions are wanted.

   ```powershell
   $env:RC_RUN_LABEL = "v1"
   uvicorn src.api.main:app
   python scripts/run_gaps.py --max-usd 1.00
   ```

3. Export the run:

   ```powershell
   python scripts/export_run.py --run runs/<run_id> --out runs/eval/<run_id>/export
   ```

4. Draw the samples:

   ```powershell
   python scripts/sample_eval.py --export runs/eval/<run_id>/export --out runs/eval/<run_id>/sample --seed 2026
   ```

5. Give each judge only the five blinded files from `sample/`: `claims_sample.csv`,
   `edges_sample.csv`, `rejected_sample.csv`, `cut_sample.csv`, `contradictions_dropped.csv`.
   Never hand over `key_*.csv` or `sample_manifest.json`. Save the answers as
   `runs/eval/<run_id>/labels/labels_sonnet.csv` and `labels_opus.csv`.

6. Score. The first call stops and lists every item where the judges disagree; write those
   items to `labels/adjudicated.csv` and score again.

   ```powershell
   python scripts/score_eval.py --keys runs/eval/<run_id>/sample --labels runs/eval/<run_id>/labels --out runs/eval/<run_id>/scores.md
   ```

7. Score the baseline with the same formulas. The output holds dev set text, so `--out` must be
   outside the repository or under `runs/` or `scratch/`.

   ```powershell
   python scripts/dev_keys.py --dev eval/dev/edges_dev_v1.json --out runs/eval/dev-baseline/sample
   python scripts/score_eval.py --keys runs/eval/dev-baseline/sample --labels runs/eval/dev-baseline/labels --out runs/eval/dev-baseline/scores.md
   ```

8. Ablations. Each one is an environment change for one replay. A control replay with the
   settings unchanged shows how much the outcomes move between two calls with the same settings.
   Replays turn the response cache on; when the app run had `RC_LLM_CACHE` on as well, the
   control replay sends the same requests, is served from the cache and repeats the run exactly.

   ```powershell
   $env:RC_RUN_LABEL = $null
   python scripts/replay_pairs.py --pairs runs/eval/<run_id>/export/compared_pairs.jsonl --label control
   $env:RC_MODEL_COMPARATOR = "gpt-5.4-nano"
   python scripts/replay_pairs.py --pairs runs/eval/<run_id>/export/compared_pairs.jsonl --label nano --max-usd 1.00
   Remove-Item Env:RC_MODEL_COMPARATOR
   ```

   ```bash
   RC_REASONING_EFFORT_COMPARATOR=none python scripts/replay_pairs.py --pairs runs/eval/<run_id>/export/compared_pairs.jsonl --label effort-none
   RC_CONTRADICTION_CHECK_ENABLED=false python scripts/replay_pairs.py --pairs runs/eval/<run_id>/export/compared_pairs.jsonl --label no-check
   ```

   Sample the replay's edges, have the judges label `edges_sample.csv` in that folder (label
   files go in the same folder), then score the run and the replay together:

   ```powershell
   python scripts/sample_eval.py --replay runs/<replay_run_id>/replay_nano.jsonl --out runs/eval/<run_id>/replay-nano
   python scripts/score_eval.py --keys runs/eval/<run_id>/sample --labels runs/eval/<run_id>/labels --out runs/eval/<run_id>/scores-nano.md --replay runs/<replay_run_id>/replay_nano.jsonl --replay-labels runs/eval/<run_id>/replay-nano
   ```

   A pair key file can be replayed too, for example
   `--pairs runs/eval/<run_id>/sample/key_rejected_sample.csv` to see which judged pairs an
   ablation turns into edges. Claim keys cannot be replayed.

## Export (`export_run.py`)

The graph has no run id. By default the export keeps the papers the run folder refers to
(`usage.jsonl` `paper_id`, and the paper ids of compared and cut pairs) and counts what it left
out in `summary.txt`; `--all-papers` keeps the whole graph. With step 1 the two are the same.
The script reads the graph once through `GraphManager.get_full_graph()`, so
`RC_NEO4J_USE_CERTIFI` and `NEO4J_DATABASE` apply as in the app. It writes no run folder.

| File | Columns or content |
|---|---|
| `papers.csv` | paper_id, title, year, status, claims |
| `claims.csv` | id, paper_id, paper_title, text, kind, quote, quote_verified, section, section_model, section_source, confidence |
| `edges.csv` | id, type, source and target claim ids, texts, paper ids and titles, strength, direction, reason, check_reason, cosine |
| `concepts.csv` | id, name, claims (run claims that relate to it), papers |
| `questions.csv` | id, question, novelty_score, novelty_basis, status, related_claim_ids |
| copied | `compared_pairs.jsonl`, `candidates_cut.jsonl`, `dropped_contradictions.jsonl`, `usage.jsonl`, `manifest.json` when present |
| `summary.txt` | counts per paper, kind, section and edge type; compared pairs per outcome; cut pairs per reason; dropped contradictions per drop; questions per novelty_basis; cost per agent, purpose and model from `config/prices.json` |

Edges have no direction property in the graph. `direction` (ab or ba, A being the claim of the
newer paper) and `cosine` come from the edge's line in `compared_pairs.jsonl`, matched on the
unordered claim pair; `summary.txt` counts edges without such a line and edges whose line has
another outcome. `reason` is the Comparator's reason and `check_reason` the contradiction
check's.

## Samples (`sample_eval.py`)

Each file gets a fresh `random.Random(seed)`. Rows are sorted by id, sampled per stratum in
sorted stratum order, then shuffled with the same generator and numbered. The same seed and
export always give the same files.

| File | Items | Population and strata | Blinded columns |
|---|---|---|---|
| `claims_sample.csv` | C01... | 20 claims per paper, every claim of a paper with fewer | item, paper, claim, quote, quote_verified |
| `edges_sample.csv` | E01... | every edge when there are at most 100, else at most 25 per type | item, system_type, claim_a, claim_b, papers_a_to_b |
| `rejected_sample.csv` | R01... | 20 per cosine band of R (below), every pair of a smaller band | item, claim_a, claim_b, papers |
| `cut_sample.csv` | K01... | 30 pairs from `candidates_cut.jsonl` | item, claim_a, claim_b, papers |
| `contradictions_dropped.csv` | D01... | every line of `dropped_contradictions.jsonl` | item, claim_a, claim_b, papers |

Item numbers get a third digit from 100 items on. In the edge and dropped files claim_a is the
source claim, so the pair reads A to B. Blinded files hold no system reason, strength or cosine.

Each `key_<file>.csv` holds item, edge_id, claim_a_id, claim_b_id, system_outcome, strength,
cosine, band, stratum, stratum_population and stratum_sample (claims: item, claim_id, paper_id,
paper, system_outcome as the kind, quote_verified, section and the stratum columns).
`sample_manifest.json` records the seed, the export folder, the run id, the band edges, the
sizes per file and stratum, and the never sampled counts.

Populations:

- **E**: the semantic edges of the export, stratified by type.
- **R**: compared pairs the model decided against, outcome `omitted`, `model_none`,
  `validation` or `strength_filter`, deduplicated by unordered claim pair. Three equal-width
  bands over the lowest to highest cosine of R; the top band includes the highest value.
  Sampling stops when a compared pair has no cosine (a `compared_pairs.jsonl` from
  `compare_pairs`, as in the dev scripts, records none).
- **D**: every dropped contradiction, judged as a census. Pairs with outcome
  `dropped_by_check` are judged here and left out of R.
- **K**: candidate pairs above the similarity threshold that selection cut; they were never
  compared. Pairs that also appear in `compared_pairs.jsonl` are left out.
- **Never sampled**: compared pairs with outcome `batch_failed` or `budget_skipped`. They are
  counted in `summary.txt`, `sample_manifest.json` and the score report.

`--replay <replay jsonl>` writes only `edges_sample.csv` and its key for the replay's edges,
with the E rule.

## Replay (`replay_pairs.py`)

The pairs go through `score_dev.predict`, which runs `ComparatorAgent.compare_pairs`: batching
by paper pair, prompt, parser, strength filter and contradiction check, all under the current
settings. Pairs are sent sorted by paper pair, original batch and line; cut pairs follow by
cosine. With the full `compared_pairs.jsonl` of a run and the same
`RC_COMPARATOR_PAIRS_PER_CALL` the replay sends the same batches as the run. The response cache
is on, so a repeated replay with unchanged requests costs nothing.

`replay_<label>.jsonl` has the fields of `compared_pairs.jsonl`, with the original claim ids,
paper ids, kinds and cosine, and the replay's batch, outcome, strength, direction, reason and
detail. The Comparator's own `compared_pairs.jsonl` and `dropped_contradictions.jsonl` in the
replay folder use replay item ids (`<item>:a`). A key file is resolved against the export named
in the `sample_manifest.json` beside it, or `--export`. A spend cap stop still writes every pair
(unsent ones as `budget_skipped`) and exits with code 3.

## Label files

`labels_sonnet.csv`, `labels_opus.csv` and `adjudicated.csv` each have the columns
item, label, should_be, confidence, note, plus quote_supports for claim items. Labels are
matched without regard to case or outer spaces.

| Items | label | Other required columns |
|---|---|---|
| C (claims) | Finding, Design choice, Trivia, Background, Not supported | quote_supports: yes or no |
| E (edges), D (dropped contradictions) | Correct, Wrong type, Wrong direction, Should be none, Unsure | none |
| R (rejected pairs), K (cut pairs) | No relation, Missed, Unsure | should_be on Missed: SUPPORTS, CONTRADICTS, REPLICATES, EXTENDS or REFINES |

Every row of every file is checked the same way. The final label of an item is the
adjudicated row when one exists, else the label both judges gave. Judges who disagree on the
label (or, for claims, on quote_supports) need an adjudicated row. When both say Missed with
different types, should_be is left empty and the items are listed. `score_eval.py` stops
before writing anything when an item has no label from a judge, a label is invalid, a
disagreement has no adjudicated row, or a file names an item that is in no key file.

## Scores (`score_eval.py`)

Only the files whose key is present are scored, so a `dev_keys.py` folder scores on its own.
Unsure is left out of every share and counted.

- **Edges**: labels, correct count and precision (Correct) per type, and precision over types
  weighted by population; the related share (Correct, Wrong type or Wrong direction) the same
  way.
- **Rejected pairs**: missed share per band and the estimated number of missed relations in R.
- **Cut pairs**: the same estimate for K, reported on its own.
- **Dropped contradictions**: the exact count of real contradictions, labelled Correct or
  Wrong direction; Wrong type is shown separately.
- **Missed relations, total**: the R estimate plus the D count, with the never sampled counts.
- **Claims**: labels per paper, quote_supports share per paper and weighted, by
  quote_verified, and system kind against final label.
- **Judge agreement**: raw agreement and Cohen's kappa per file on the label, on Correct or not
  for edges and dropped contradictions, and on quote_supports for claims.
- **Replay** (with `--replay` and `--replay-labels`): the edge tables and agreement for the
  replay's edge sample, after checking that every key is an edge of the replay file and that the
  populations match it.

## Formulas

All intervals are 95 percent, z = 1.96. For x of n judged items the Wilson interval is

```
c = (x + z^2/2) / (n + z^2)
w = z * sqrt(x*(n - x)/n + z^2/4) / (n + z^2)
[L, U] = [c - w, c + w]
```

A share over strata h, with population N_h, n_h judged items, x_h counted, p_h = x_h / n_h and
Wilson interval [L_h, U_h], is combined with the MOVER approach for combining Wilson intervals
(Zou and Donner, 2008): each side of each stratum's Wilson interval is treated as a normal
margin and the margins are added in quadrature, side by side:

```
W_h = N_h / sum(N)          (the item weight N_h / n_h, normalized)
p = sum(W_h * p_h)
lower = p - sqrt(sum((W_h * (p_h - L_h))^2))
upper = p + sqrt(sum((W_h * (U_h - p_h))^2))     clipped to [0, 1]
```

With one stratum this is the Wilson interval, and the interval always contains p. Adding a
symmetric half-width to the Wilson centers instead can leave p outside its own interval when
several strata have few or no counts, which is why each side is combined separately.

The estimated number of missed relations uses N_h in place of W_h:

```
M = sum(N_h * p_h)
lower = M - sqrt(sum((N_h * (p_h - L_h))^2))
upper = M + sqrt(sum((N_h * (U_h - p_h))^2))     clipped to [0, sum(N)]
```

The total adds the exact D count to M and to both bounds. Strata with no judged item are left
out of an estimate and named in the report.

No finite population correction is applied: the judged items are treated as a sample of the
system's outputs, including strata that were taken whole. Intervals therefore describe the
system that produced the run, and a stratum judged in full still has a width.

Cohen's kappa is (p_o - p_e) / (1 - p_e), with p_o the raw agreement and p_e the sum over
labels of the product of the two judges' label shares. When p_e = 1 (both judges used one and
the same label for every item) kappa is undefined; the report says so and shows the raw
agreement.

The unit tests in `tests/test_eval_stats.py` check these formulas against hand-computed
values.

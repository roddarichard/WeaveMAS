# WeaveMAS

This repository is a research prototype for studying whether structured collaboration can improve Chinese-to-English poetry translation while using fewer expensive judge calls. It combines independent translation drafts, a hypergraph debate among specialist judges, learned pruning and model-tier policies, and a final editor. The translation drafts and editor are deliberately kept outside the optimized graph: only the judge debate is pruned or quantized.

The code provides a runnable workflow and training/evaluation tools. It does not establish that multi-agent debate outperforms a single model, that the learned policies generalize, or that the estimated cost corresponds to provider billing. Treat experimental results as hypotheses to test with held-out poems and blind human ratings.

## How a translation is produced

For each Chinese source poem, inference runs the following stages:

1. **Create independent drafts.** Three translator calls use `prompts/translator.txt`. They see the source only; they do not see each other's drafts and are not nodes in the hypergraph.
2. **Run the judge probe.** Five judges each evaluate all three drafts on accuracy, fluency, terminology, and style. They have different assigned personas (source fidelity, fluency, cultural and historical context, style and register, and adversarial review). Their initial evaluations form the probe: the first, full-cost round that supplies actual judge outputs to the optimization policies.
3. **Choose what to prune.** AgentPrune embeds the judges' probe outputs, finds pairs whose cosine similarity meets the configured threshold, and uses a hypergraph neural network to choose among keeping both judges, removing the left judge, or removing the right judge for each candidate pair. A judge removed here does not participate in later debate rounds. The initial probe has already happened, so its calls and cost remain.
4. **Choose debate model tiers.** AgentQuant uses another hypergraph neural network to select the cheap or expensive model for each remaining judge in later rounds. The initial probe always uses the expensive probe function. Hyperedges with fewer than two active judges are automatically inactive.
5. **Debate.** Remaining judges exchange their prior-round outputs in a shared judge-only hyperedge. Each round reads a snapshot of the previous round, so judges update in rounds rather than seeing partially generated same-round responses. `prompts/debate.txt` asks for brief source- and draft-quoted claims, responses to peers, and explicit reporting of score or recommendation changes.
6. **Edit the final translation.** One editor call uses `prompts/editor.txt` to review the source, all three drafts, and the surviving judges' probe/debate history, then produce a single translation. The editor is outside the graph and is never pruned or quantized.

The editor is the system's final output. During policy training, that output is scored to provide a quality signal; during inference, it is returned as the translation. The policies observe the judge probe outputs and graph structure, not the translator or editor nodes.

### Roles at a glance

| Role | Count | Sees | Part of optimized graph? | Purpose |
| --- | ---: | --- | --- | --- |
| Translator | 3 | Chinese source | No | Supply independent candidate translations |
| Judge | 5 | Source and all three drafts; then peer judge outputs | Yes | Evaluate and debate translation evidence |
| Editor | 1 | Source, all drafts, judge history | No | Synthesize the final translation |
| Quality evaluator | 1 call per scored output | Source and one output | No | Provide a training or experiment score |

## Hypergraph and optimization

`src/MAS/graph_factory.py` defines five judge nodes and one undirected collaboration hyperedge containing all five. A hyperedge represents a shared collaboration group: in an active debate round, each judge can read the previous-round output of every other active member. `src/MAS/executor.py` runs the probe and subsequent synchronous rounds and records node outputs, calls, tokens, and weighted cost.

Both learned policies use a hypergraph encoder implemented in `src/MAS/policies.py`. Its node features combine an embedding of the judge's actual probe output, node identity, graph connectivity, output length/cost features, and protection/cheap-tier features. Similar-output judge pairs are added as two-node incidence links for message passing. The default embedding provider is `sentence-transformers/all-MiniLM-L6-v2`.

**AgentPrune** acts only on output-similar pairs whose similarity is at least the threshold (default `0.90`). For each pair it predicts `keep_both`, `remove_left`, or `remove_right`; overlapping decisions are skipped after a judge has already been removed. It does not independently delete hyperedges. A hyperedge becomes inactive when fewer than two of its members remain.

**AgentQuant** predicts whether each unpruned judge should use the cheap model in later rounds. The default relative cost weights in `src/MAS/graph_factory.py` and `src/MAS/structures.py` are `1.0` for the expensive model and `0.15` for the cheap model. These are configurable research weights, not live token prices or dollar costs.

The policies optimize sampled execution plans with a policy-gradient objective. The reward is evaluator quality minus a weighted judge-graph cost ratio, with an added penalty when quality falls below 90% of the corresponding unoptimized baseline. The pruning baseline is the full judge debate; the quantization baseline uses the learned deterministic pruning plan with expensive debate calls. Training also scores a probe-only editor output on the same source and drafts, then logs its score beside debate-assisted outputs. Because the optimized judge plan can differ, this is a diagnostic comparison rather than an isolated causal test of debate.

Pruning is decided from the probe and applied to later rounds, not reevaluated after each debate round. Quantization is likewise selected from probe features and used for subsequent debate calls. The initial five-judge probe therefore sets a floor on judge-graph work.

## Repository map

```text
prompts/
  translator.txt               Independent draft prompt
  judge.txt                    Initial multi-draft evaluation prompt
  debate.txt                   Peer-response and evidence prompt
  editor.txt                   Final synthesis prompt
  single_agent.txt             Direct-translation baseline prompt
  poetry_llm_evaluator.txt     Three-dimension poetry rubric
src/MAS/
  client.py                    Model requests and role-specific prompt builders
  graph_factory.py             Judge personas and judge-only graph
  hypergraph.py                Graph validation and topology utilities
  executor.py                  Probe, debate rounds, and cost accounting
  policies.py                  Hypergraph neural network pruning/quantization policies
  training.py                  Policy-gradient training and JSONL metrics
  train_prune.py               Train AgentPrune
  train_quant.py               Train AgentQuant from a prune checkpoint
  run_inference.py             Run the optimized workflow
  compare_single_agent.py      Paired system versus single-model experiment
  eval.py                      Automatic quality evaluators
  summarize_comparison_runs.py Pivot comparison JSONL files into a table
data/raw/                       Example JSONL datasets
models/                         Policy checkpoints (when present)
runs/                           Example inference, training, and comparison logs
```

## Setup

The project requires Python 3.14 or later and uses `uv` for dependency management.

```sh
uv sync
```

The model client uses the DeepInfra OpenAI-compatible API. Create a local `.env` file (it is ignored by Git) and configure at least:

```dotenv
DEEPINFRA_API_KEY=your_api_key
EXPENSIVE_MODEL=your_expensive_model_id
CHEAP_MODEL=your_lower_cost_model_id
```

Optional role overrides are `TRANSLATOR_MODEL`, `EDITOR_MODEL`, `LLM_EVALUATOR_MODEL`, and `SINGLE_AGENT_MODEL`. Translator, editor, evaluator, and single-agent baseline default to `EXPENSIVE_MODEL`. Judge probe/debate calls use `EXPENSIVE_MODEL`; subsequent debate calls use `CHEAP_MODEL` only when AgentQuant selects that tier. Use the same model configuration for comparisons where you want to isolate the workflow rather than model choice.

The code also has a Google GenAI path for the configured model ID `gemini-3.5-flash-lite`; that path requires the Google GenAI credentials expected by its client library. Other model IDs are sent through the DeepInfra-compatible client.

## Input data

Training and comparison datasets are JSON Lines files: one JSON object per example. The loader requires `task`; `source` and `reference` are optional fields, but evaluator requirements vary.

```json
{"task":"Translate the following from Chinese to English: 春眠不觉晓。","source":"春眠不觉晓。","reference":"In spring, one sleeps unaware of dawn."}
```

`source` should contain the Chinese poem. If absent, the system extracts it from a task beginning with a translation instruction. `reference` is used by reference-based metrics. Keep training, development, and held-out test poems separate when reporting generalization; the comparison runner accepts an explicit `--data` path for this reason.

## Train the policies

Train pruning first. It produces `models/prune.pt` by default and appends rollout/epoch records to `runs/prune-pilot.jsonl`.

```sh
uv run python src/MAS/train_prune.py --data data/raw/data.jsonl --evaluator llm
```

Then train quantization using that prune checkpoint. It produces `models/quant.pt` and `runs/quant-pilot.jsonl` by default.

```sh
uv run python src/MAS/train_quant.py --data data/raw/data.jsonl --prune-checkpoint models/prune.pt --evaluator llm
```

Both commands accept `--evaluator token-f1`, `chrf`, `bleu`, `comet`, or `llm`. Token F1, chrF, and BLEU require a reference translation. COMETKiwi uses the Chinese source and system output, and requires its optional `comet` package/model assets. The LLM evaluator uses `prompts/poetry_llm_evaluator.txt` to score beauty of form, meaning, and sound from 1 to 5, then maps their average to a 0–1 quality scale. It requires the Chinese source and adds an evaluator call for each scored output.

The training options include `--epochs`, `--samples`, `--rounds` and `--similarity-threshold` (pruning training), plus `--cost-weight`, `--learning-rate`, `--seed`, `--output`, and `--metrics-path`. Defaults are defined in `src/MAS/train_prune.py` and `src/MAS/train_quant.py`; `--rounds` is set while training pruning and then read from its checkpoint during quantization training. The checkpoints record the graph layout and training settings. If judge node or edge IDs change, retrain pruning and then quantization before inference; the runners check checkpoint compatibility.

Training makes many model calls and writes metrics incrementally. Use `--output` and `--metrics-path` to keep runs separate. Keep evaluator model and rubric consistent when comparing policy runs.

## Run inference

With compatible `models/prune.pt` and `models/quant.pt` checkpoints and model credentials configured:

```sh
uv run python src/MAS/run_inference.py --task "Translate the following from Chinese to English: 春眠不觉晓。"
```

The client prints a running model-request counter, and the script writes the structured result to `runs/inference-pilot.json` (the current output path is defined in `src/MAS/run_inference.py`). The JSON includes the three drafts, judge probe and final debate outputs, selected pruned/quantized judges, policy probabilities, token/cost estimates, and editor translation.

## Compare against a single-agent baseline

The comparison runner evaluates the optimized translator–judge–editor workflow against one direct source-to-English model call on each same poem. It also writes a blind A/B rating sheet and a separate key that maps A/B back to the systems.

```sh
uv run python src/MAS/compare_single_agent.py \
  --data data/raw/test.jsonl \
  --evaluator llm \
  --repeats 3
```

Use poems held out from policy training. The runner writes three files under `runs/` by default: paired automatic results, a randomized blind sheet, and its condition key. It refuses to overwrite existing files. Share only the blind sheet with human raters; retain the key until ratings are complete. For LLM evaluation, the paired results include raw 1–5 scores for beauty of form, meaning, and sound, plus an aggregate score. Other evaluator choices do not produce those dimension scores.

Repeats of one poem are repeated generations, not independent poems. The summary's bootstrap interval resamples poems and averages repeats within each poem. Human ratings in the blind sheet are initially blank and must be collected separately. Automatic evaluator scores are not human ratings.

Token counts are approximate estimates. The comparison reports estimated total tokens and judge-graph weighted cost separately; evaluator calls are excluded from those cost figures. The weighted cost uses configured relative model-tier weights and should not be interpreted as provider billing. Compare paired poem-level differences and report the model IDs, evaluator, data split, checkpoints, temperature, and repeat count.

## Inspect comparison tables and metrics

To pivot `system-vs-single-agent*.jsonl` files into a Markdown table with one column per run and rows for each condition (multi-agent, single-agent, and multi-agent minus single-agent) and metric:

```sh
uv run python src/MAS/summarize_comparison_runs.py
```

The default output is `runs/comparison-scores.md`. Choose files or format explicitly with `--inputs file1.jsonl file2.jsonl`, `--format csv`, and `--output runs/comparison-scores.csv`. Missing dimension scores in older runs are displayed as `NA`; they cannot be reconstructed from aggregate-only records.

Training JSONL files contain both `rollout` and `epoch` records. They include quality and cost ratios, pruning/quantization actions, debate evidence and change counts, editor output, and paired probe-only/debate-assisted scores. These diagnostics can reveal repeated arguments or unchanged recommendations. They do not establish that a particular debate turn caused the editor's choices.

## Evaluation limits

- A language-model evaluator is a useful, repeatable proxy, not a substitute for expert human judgment. The poetry rubric intentionally measures form, meaning, and sound and can still reflect evaluator bias.
- Reference-based overlap metrics can penalize valid alternative translations. Use them with appropriate interpretation.
- The probe costs are always incurred before pruning decisions are applied, so pruning only reduces later judge-debate work.
- Similarity is based on judge output text embeddings. High semantic similarity is a candidate signal for the learned policy, not proof that a judge is redundant.
- Approximate token counts and relative weighted costs are not dollar-cost measurements.
- Small datasets, repeated generations, and model stochasticity limit statistical conclusions. Prefer held-out poems, paired comparisons, multiple human raters, and uncertainty estimates clustered by poem.

## License and citation

No license or citation metadata is included in the current repository. Add the license and attribution details you intend before publishing. This README describes the current code; it does not claim benchmark-level effectiveness.

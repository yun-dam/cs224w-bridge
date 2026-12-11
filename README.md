# Graph Neural Retrieval Contexts for LLM Agents Querying Building Knowledge Graphs

Code, checkpoints and contexts for answering natural-language questions over building knowledge graphs (Brick and
ASHRAE 223P) with an LLM agent that receives a question-specific context built by graph neural networks, evaluated
on the BuildingQA benchmark.

Context configurations:

| Config | Context given to the agent |
|---|---|
| E0 | none |
| E1 | triples retrieved by text similarity to the question (text kNN) |
| E5 | schema skeleton only |
| E9 | full learned context: skeleton + learned query candidates and attribute menus |

## Repository layout

```
retriever/                  GNN retriever: graphs, training data, models, training, contexts
  paths.py                  file layout, building lists and groups
  data/buildings.json       training buildings (train / val split, Brick and 223P groups)
  data/paraphrases.jsonl.gz paraphrased questions of the synthetic training queries
  acquire.py                download the source graphs of the training buildings
  clean.py                  remove embedded ontology terms from a building graph
  graph.py                  graph tensors (nodes, attribute nodes, relations, text features, primary types)
  labels.py                 labels of gold SPARQL queries (nodes, edges, answers, class-level path)
  synth.py, synth_long.py   synthetic multi-column and long-path training queries
  paraphrase.py             question texts of the synthetic queries
  prep.py                   training samples (gold paths and sibling paths)
  model.py, train.py        NBFNet-QC retriever and its training
  qt_graph.py, qt_schema.py query actions and schema graph of the 223P query-template decoder
  qt_labels.py              action-sequence labels
  qt_model.py, qt_train.py  query-template decoder and its training
  retrieve.py               inference graphs, node scores, text-kNN triples (E1), path queries
  skeleton.py               schema skeletons (E5)
  beam.py                   GNN beam-search query candidates and attribute menus
  qt_decode.py              query-template candidates (223P)
  contexts.py               E1 / E5 / E9 contexts of the BuildingQA questions
common/                     RDF helpers and the BuildingQA question list (shared)
evaluation/                 evaluation driver (run, score), gold rows, LLM adapters
BKGQA/                      agent and prompts
artifacts/checkpoints/      gnn_brick.pt, gnn_s223.pt, qt_s223.pt
artifacts/contexts/         contexts_E1.json, contexts_E5.json, contexts_E9.json
results/rowf1_per_run.csv   Row-F1 per LLM, configuration, run and building
scripts/                    setup, graph preparation, context generation, training, evaluation, scoring
blog/                       blog post; blog/code: retriever comparison (Table 3) and figure sources
```

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
bash scripts/setup_data.sh
```

`setup_data.sh` clones the [BuildingQA benchmark](https://github.com/INFERLab/BuildingQA) into `data/BuildingQA`
at commit `b792a62`. Questions, gold queries, building graphs, ontologies and the official metrics
(`data/BuildingQA/metrics.py`) are read from there.

LLM access:

* Gemini models are called through the Vertex AI SDK: set `GOOGLE_CLOUD_PROJECT` and application-default credentials.
* GPT-OSS 120B, Nemotron Super 3 and Qwen 3.8 Flash Next are called through an OpenAI-compatible chat API (for
  example a vLLM server). Copy `.env.example` to `.env` and set `LLM_BASE_URL` and `LLM_API_KEY`. If your endpoint
  uses other model names, pass them with `LLM_MODEL`.

## Running the evaluation

Build the gold answers once, then run any LLM and configuration (three runs each) and score:

```bash
python -m evaluation.gold
bash scripts/run_eval.sh gpt-oss-120b E9 1 2 3
bash scripts/score.sh
```

LLMs: `gemini-2.5-flash`, `gemini-4-hydrogen`, `gpt-oss-120b`, `nemotron-super-3`, `qwen-3.8-flash-next`.
Configurations: `E0`, `E1`, `E5`, `E9`. To run everything:

```bash
for llm in gemini-2.5-flash gemini-4-hydrogen gpt-oss-120b nemotron-super-3 qwen-3.8-flash-next; do
  for config in E0 E1 E5 E9; do
    bash scripts/run_eval.sh $llm $config 1 2 3
  done
done
bash scripts/score.sh
```

`scripts/run_eval.sh` sets the model and options for each LLM: Gemini 4 Hydrogen uses the native function-calling
controller (`BKGQA_FC=1`), GPT-OSS 120B uses reasoning effort `medium`, and for the open-weight models the run number
is passed as the sampling seed. The contexts are read from `artifacts/contexts/buildingqa` (override with
`CONTEXTS=<dir>`); `WORKERS` sets the number of parallel questions (default 4). Each question is answered in a fresh
process with a 1500 s limit, and results go to `runs/e2e_bkgqa/<config>_<llm>/<run>/records/`. Re-running a command skips
questions that already have a record; questions that failed for infrastructure reasons (rate limits, server or
connection errors) can be re-run with `RERUN_ERRORS=<error name> bash scripts/run_eval.sh <llm> <config> <run>`, for
example `RERUN_ERRORS=RateLimitError`.
`scripts/score.sh` writes `runs/e2e_bkgqa/scores.json`, a per-building Row-F1 table to `runs/tables.md` and
Row-F1 per LLM, configuration, run and building to `runs/rowf1_per_run.csv`, the file shipped as
`results/rowf1_per_run.csv` (the source of the blog's BuildingQA tables and figures).

## Regenerating the contexts

```bash
bash scripts/prepare_graphs.sh
bash scripts/make_contexts.sh
```

`prepare_graphs.sh` writes the gold rows, cleans the BuildingQA graphs and builds the graph tensors and the 223P
schema graph; `make_contexts.sh` generates E1, E5 and E9 contexts with the shipped checkpoints into
`runs/contexts/buildingqa` (`python -m retriever.contexts`) and compares them with `artifacts/contexts`. E1 is
reproduced exactly and E5 up to tie-breaking in the schema lines. In E9, the candidate queries are largely
reproduced, while sample rows, example values and coverage counts come from unordered SPARQL results and vary
between generations.

Brick buildings use `gnn_brick.pt` with GNN beam-search candidates; the 223P building (b59) uses `qt_s223.pt`
for query-template candidates, anchored with `gnn_s223.pt`, followed by the GNN beam-search candidates of
`gnn_s223.pt`. Other checkpoints can be passed with `--brick-ckpt`, `--s223-ckpt` and `--qt-ckpt`.

## Training the retriever

The retriever is trained on the Build2SPARQL training buildings (163 buildings: 154 train, 9 validation; 151 Brick
and 12 ASHRAE 223P, listed in `retriever/data/buildings.json`).

Data:

* Build2SPARQL v1.0 questions and gold SPARQL queries: one JSON file per building in `data/Build2SPARQL_v1.0/`.
* Source graphs: `python -m retriever.acquire` downloads them into `runs/data/ttl/` (BuildGraph from Zenodo, Mortar
  and Brick reference models, compiled open223 models).
* Ontologies: Brick and 223P from `data/BuildingQA/bschema/ontologies` (`scripts/setup_data.sh`).

Then

```bash
bash scripts/train_retriever.sh
```

runs the whole chain:

1. data: cleaned graphs (`runs/data/clean`), graph tensors in both typings (`runs/graphs`), labels of the gold
   queries (`runs/labels`), synthetic queries (`runs/synth`, `runs/synth_long`), training samples (`runs/prep/brick`,
   `runs/prep/s223`), 223P decoder schemas and labels (`runs/qt`);
2. GNN: `gnn_base` (all buildings, from scratch) → `gnn_brick` (Brick buildings), and `gnn_base` →
   `gnn_s223_base` (all buildings, degree-normalised messages) → `gnn_s223` (223P buildings);
3. query-template decoder: `qt_base` (all buildings) → `qt_s223` (223P buildings).

Checkpoints and training logs are written to `runs/checkpoints/<name>.pt` and `<name>.jsonl`; `gnn_brick.pt`,
`gnn_s223.pt` and `qt_s223.pt` correspond to the shipped checkpoints. Use them with
`python -m retriever.contexts --brick-ckpt runs/checkpoints/gnn_brick.pt --s223-ckpt runs/checkpoints/gnn_s223.pt
--qt-ckpt runs/checkpoints/qt_s223.pt --out runs/contexts/retrained`.

The two retrievers differ in how an instance's primary type is chosen (`retriever/graph.py`): the Brick retriever
uses the deepest asserted class, the 223P retriever the most specific one (rarest in the building, keeping
building-defined subclasses). The synthetic training queries come with paraphrased questions from
`retriever/data/paraphrases.jsonl.gz`; queries without one there keep their template question, or can be
paraphrased with Gemini 2.5 Flash (`--llm`, needs `GOOGLE_CLOUD_PROJECT`).

Compute: data preparation runs on CPU (`PROCS` parallel workers, default 8) and takes a few hours, most of it in
executing the gold and synthetic queries. Training takes about 4 hours on one A100-40GB GPU (GNN about 2.6 hours,
decoder about 1.4 hours) and also runs on CPU, much slower. Each training command accepts `--max-steps` and
`--val-max-q` for quick checks.

## Citation

```bibtex
@article{ko2026gnncontext,
  title  = {Graph Neural Retrieval Contexts for LLM Agents Querying Building Knowledge Graphs},
  author = {Ko, Yun-Dam},
  year   = {2026},
  note   = {Under review}
}
```

## License

MIT, see `LICENSE`.

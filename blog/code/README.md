# Code for the blog post

This folder holds the code behind what the [blog post](../README.md) covers that is not part of the BRIDGE pipeline itself: the retriever comparison (Step 1, Table 3) and the figures. The end-to-end pipeline (graph building, training data, NBFNet-QC training, query candidates, contexts, LLM agent and BuildingQA evaluation) is the rest of the repository; see the [top-level README](../../README.md).

## Where each part of the post lives

| blog section | code |
| --- | --- |
| Dataset and Task: graph tensors, attribute nodes, inverse edge types | [`retriever/graph.py`](../../retriever/graph.py) (`build`) |
| Dataset and Task: relation graph | [`retriever/graph.py`](../../retriever/graph.py) (`relation_graph`) |
| Dataset and Task: supervision from the gold query, long-path synthetic queries | [`retriever/labels.py`](../../retriever/labels.py), [`retriever/synth_long.py`](../../retriever/synth_long.py), [`retriever/prep.py`](../../retriever/prep.py) |
| Methods: NBFNet-QC (soft seeding, relation GNN, `ConditionalConv`), output heads | [`retriever/model.py`](../../retriever/model.py) |
| Methods: MLP, GCN, CompGCN, CompGCN-QC; Implementation: the CompGCN layer | [`experiments/encoders.py`](experiments/encoders.py) |
| Methods: loss; Implementation: `k_hop_subgraph` edge region, training loop | [`retriever/train.py`](../../retriever/train.py) |
| Methods: from retriever scores to query candidates | [`retriever/beam.py`](../../retriever/beam.py), [`retriever/contexts.py`](../../retriever/contexts.py) |
| Retriever Evaluation, Step 1 (Table 3) | [`experiments/`](experiments) (below) |
| Results: Tables 7 and 8 (BRIDGE rows) | [`scripts/run_eval.sh`](../../scripts/run_eval.sh), [`scripts/score.sh`](../../scripts/score.sh); Row-F1 per run in [`results/rowf1_per_run.csv`](../../results/rowf1_per_run.csv) |
| Figures 1, 2 and 3 | [`figures/kg_example.html`](figures/kg_example.html), [`figures/pipeline.html`](figures/pipeline.html), [`figures/conditioning.html`](figures/conditioning.html) |
| Figures 4, 5 and 7 | [`figures/plot_rowf1.py`](figures/plot_rowf1.py), [`figures/plot_baselines.py`](figures/plot_baselines.py), [`figures/plot_gates_schema.py`](figures/plot_gates_schema.py) |

## Retriever comparison (Table 3)

`experiments/` trains NBFNet-QC and the six comparison models with the same loss, data and budget, and scores them on the 33 held-out Build2SPARQL buildings ([`brickqa_g_split.json`](experiments/brickqa_g_split.json)). The training and validation code is `retriever.train` itself, so only the model differs.

```bash
python blog/code/experiments/aggregate_seeds.py      # Table 3 from the stored results
```

`results/retriever_eval_s{0,1,2}.json` hold the per-seed test results (all 33 buildings, by stratum), `results/retriever_eval_knn.json` the Text-kNN row, and `results/train_logs/` the training logs. Table 3 reports the 27 Brick buildings (BuildGraph, Mortar and the Brick reference models) pooled per question; the command above reproduces every row.

To rerun from scratch, prepare the training samples (`scripts/train_retriever.sh`, data steps), then per seed:

```bash
bash blog/code/experiments/seed_chain.sh 0           # train 7 models, then evaluate them on the test split
python blog/code/experiments/aggregate_seeds.py runs/exp/retriever_eval_baselines*.json
python blog/code/experiments/eval_baseline.py --models artifacts/checkpoints/gnn_brick.pt --knn --graphs runs/graphs/deepest
```

As a check, the last command on the shipped NBFNet-QC checkpoint gives node R@10 0.965, edge R@50 0.959 and path Hit@1 0.870 on the 27 Brick test buildings (Table 4, default row).

| file | content |
| --- | --- |
| `encoders.py` | encode-then-match MLP / GCN / CompGCN and question-conditioned CompGCN-QC, with NBFNet-QC's heads |
| `harness.py` | data loading, test metrics (node R@k, edge R@k, path Hit@k, answer F1) and Text-kNN |
| `train_baseline.py` | one training loop for all models (`retriever.train.batch_loss`, `eval_paths`) |
| `eval_baseline.py` | test-split evaluation per stratum and for the pooled Brick buildings |
| `aggregate_seeds.py`, `seed_chain.sh` | mean ± s.d. over seeds; one seed end to end |

The experiments were written by Vaishnavi Thumuganti for the earlier `kgctx` package and ported here to `retriever/`. The ablations of Step 2 and the beam comparison of Step 4 come from development runs that are not part of this folder.

## Figures

The figure scripts need `matplotlib` (and `scripts/make_medium.py` also `markdown` and `Pillow`) on top of
`requirements.txt`. The plots read `results/rowf1_per_run.csv` (Figures 4, 5) or the Gates Brick model (Figure 7) and write to `blog/figures/`:

```bash
python blog/code/figures/plot_rowf1.py
python blog/code/figures/plot_baselines.py
python blog/code/figures/plot_gates_schema.py <gates_building-v3.ttl>
```

Figures 1, 2 and 3 are HTML pages rendered at 2x with headless Chrome (1344 × 375, 1344 × 742 and 1344 × 546 px):

```bash
chrome --headless=new --force-device-scale-factor=2 --window-size=1344,375 --screenshot=blog/figures/kg_example.png blog/code/figures/kg_example.html
chrome --headless=new --force-device-scale-factor=2 --window-size=1344,742 --screenshot=blog/figures/pipeline.png blog/code/figures/pipeline.html
chrome --headless=new --force-device-scale-factor=2 --window-size=1344,546 --screenshot=blog/figures/conditioning.png blog/code/figures/conditioning.html
```

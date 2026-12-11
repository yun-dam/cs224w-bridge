# BRIDGE: Bridging Large Language Models and Building Knowledge Graphs with Inductive Graph Neural Retrieval

*By Yun-Dam Ko and Vaishnavi Thumuganti as part of the Stanford CS224W course project.*

Imagine you manage an office building, and someone reports that a meeting room on the second floor is too warm. Which equipment supplies air to that room? What does its temperature sensor read right now? Facility managers ask questions like these every day, and the building usually already has the data to answer them. That data lives in a knowledge graph (KG) built with the Brick ontology, which connects rooms, equipment and sensors. The catch is that querying this graph means knowing exactly how those relationships are represented and how to write a SPARQL query.

Our pipeline, BRIDGE, lets facility managers ask these questions in natural language. It has three parts. A graph neural network (GNN) retriever learns from the graphs of many other buildings and is then used, without retraining, on a building it has never seen, where it finds the part of that building's graph the question needs. A beam search then grows the best-scored edges into paths one step at a time, keeping only the few most promising partial paths at each step, and turns them into executable query candidates. A large language model (LLM) agent, adapted from BrickQA \[4\], then uses those candidates to write the final SPARQL query. In the experiments we study these parts one at a time and use the name BRIDGE only for the complete system.

We ask two research questions (RQs). In short, here is what we found:

1. **RQ1: Can a retriever trained on other buildings find what a question needs in a new building?** Yes, if the question enters message passing. Retrievers that encode the graph first and match the question afterwards miss most of the edges a query needs. Conditioning message passing on the question finds 96% of them, against 61% for text similarity.
2. **RQ2: Does the retrieved context help an LLM agent answer building questions correctly?** Yes, most on large graphs. With the full context, answer accuracy (Row-F1) rises for all five LLMs we tried, by 0.024-0.130 over no context. Compared with a summary of the graph's schema alone, the retrieved query candidates add up to 0.085 for three of the five LLMs; the two LLMs that already do best with the schema summary stay level. With Gemini 2.5 Flash, BRIDGE comes within 0.015 Row-F1 of the best published system at a third of its cost, and beats every published system on the largest benchmark graph.

We first cover the background (building data, Brick graphs, question answering over graphs) and why buildings make it hard, then the candidate retrievers we built in PyTorch Geometric (PyG), how we chose among them, and the results on the BuildingQA benchmark. The end-to-end code is at [https://github.com/yun-dam/cs224w-bridge](https://github.com/yun-dam/cs224w-bridge), and the code specifically for what this post covers is at [https://github.com/yun-dam/cs224w-bridge/tree/main/blog/code](https://github.com/yun-dam/cs224w-bridge/tree/main/blog/code).

## Background

### Building Data

Large buildings are run by a *building automation system* (BAS). It reads thousands of points, which are sensors (a room's temperature), setpoints (the temperature the room should be at) and commands (open this damper to 40%). Many of them are logged every minute. With this data, you could catch faults early, plan maintenance before equipment breaks, and run the building on less energy.

Most points belong to heating, ventilation and air conditioning (HVAC) equipment. You only need to know three kinds to follow this post:

- An air handling unit (AHU) is a large unit, often on the roof, that heats or cools air and pushes it into the ducts.
- A variable air volume (VAV) box sits in the ducts and controls how much of that air reaches one area.
- A zone is the room or group of rooms a VAV serves, usually with its own temperature sensor.

Air flows AHU → VAV → zone. A typical building has a handful of AHUs and hundreds of VAVs and zones.

In the BAS, each point is just a string chosen by whoever installed it, and every vendor and building names things differently. A fault-detection tool written for one building therefore does not run on the next until an expert maps every point by hand \[2\]. This is a big reason such tools rarely get past pilot projects \[1\].

### Brick Knowledge Graphs

Semantic models solve the naming problem by describing the building as a KG. The most widely used ontology for this is Brick \[3\]. In a Brick graph:

- **Nodes** are equipment, spaces and points. Each node is typed by an ontology class such as `brick:VAV`.
- **Edges** are typed relations. For example, `feeds` means air flows from one thing to the other, and `hasPoint` attaches a sensor to a piece of equipment or a zone.
- Each fact is a triple, such as (VAV-201, feeds, Room 201).

![A slice of a Brick building knowledge graph](figures/kg_example.png)

*Figure 1: A slice of a Brick building knowledge graph. For "Which VAVs feed Room 201?" the answer is VAV-201 (blue); VAV-202 has the same class and neighborhood shape.*

To get an answer, you query this graph in SPARQL, roughly the SQL of KGs. "Which VAVs feed Room 201?" becomes:

```sparql
SELECT ?vav WHERE {
  ?vav a brick:VAV ;
       brick:feeds :Room_201 .
}
```

This example is short, but real building knowledge graphs are not that simple. Equipment and point names are repetitive alphanumeric codes, like `VAV-3-289-B` next to `VAV-3-289-C`, that are easy to confuse. A correct query has to follow exactly how those things are related, using the exact class and relation names of the ontology and of this particular building. Most facility managers don't have that skill, so these graphs often go unused \[4, 5\].

### Question Answering over Knowledge Graphs

KG question answering (KGQA) aims to close this gap. A user asks a question in natural language, and the system turns it into a query that runs on the graph, so the answer comes back as rows of the building's own data \[4, 5\]. Approaches fall into three groups \[15\]. *Retrieval* methods score parts of the graph and pick out the answer directly, without writing a query \[16, 17\]. *Semantic parsing* methods translate the question into SPARQL in one step, usually after training on many question-query pairs from one large graph such as Wikidata \[18, 19, 20\]. *LLM agents* explore the graph with tools, such as entity search and trial queries, and build the query step by step \[21, 22, 23, 24\].

Nobody can label thousands of questions for every new building, so a building KGQA system has to work on graphs it has never seen. LLM agents make this possible without per-building training. BuildingQA \[5\] is the first standard benchmark for measuring it. Its questions are built from practitioners' SPARQL queries over real building models, and each is paired with the table its gold query returns. BrickQA \[4\] is an LLM agent built for Brick. It breaks the question into parts, explores the schema with search tools, and checks each query before running it. Our pipeline combines retrieval and an LLM agent. A GNN retrieves the part of the graph that matters, and the agent writes the query from it.

## Challenges and Research Questions

LLMs can write SPARQL, so you might think KGQA on these graphs is solved. On building knowledge graphs it is not:

- **The graph does not fit in a prompt.** BLDG11, the largest graph in BuildingQA, has 62,578 triples and 13,606 entities in its file \[4\]. Most of these triples are a copy of the Brick ontology embedded in the file, such as its rules, tags and class definitions. Without that copy, 8,618 triples describe the building itself. Putting all of it in the prompt is too costly, so the LLM can only see a slice, and it has to be the right one. A wrong slice is even worse than none. On BLDG11, the BrickQA agent failed more often when given the first 100 triples of the file than when given no triples at all \[4\].
- **Look-alike entities differ only in long relation paths.** Building knowledge graphs are dense and repetitive, and their labels are often opaque tags such as `AHU_1_SAT` \[4, 5\]. In Figure 1, VAV-201 and VAV-202 have the same class and the same neighborhood shape, so matching question words against node names cannot tell them apart. Only their chains of relations to the entities in the question can, and these chains are often several hops long. For example, a zone's sensors usually hang off the VAV that feeds the zone, not the zone itself. On BLDG11, every BrickQA answer that failed on row matching involved a wrong relation path, often with the right entity types already found \[4\].
- **Questions and graphs use different words.** People say "which units serve this room?", but the graph says `brick:feeds`. BuildingQA measured this gap. The terms in its questions match the ontology terms of the gold query exactly only 9-13% of the time, and in meaning only 32-42%, against up to 58% and 84% on general-domain KGQA benchmarks \[5\]. Questions are also often underspecified about what to return, and BrickQA's most common failure is a query with a different number of columns than the gold one \[4\].
- **Every building is modeled differently.** Brick fixes the vocabulary, not how a building uses it, so the same sensor can hang off a VAV, a zone or a room depending on who modeled the building \[4\]. LLMs tend to fall back on the generic structure they know, inventing classes and relations that do not exist or missing site-specific choices \[4, 5\].

As a result, on BuildingQA \[5\], a general-domain LLM agent reaches a Row-F1 of only 0.43 on its three Brick buildings, and the best published Brick system, which places 5,000 raw triples in the prompt, reaches 0.60 \[4\].

If you have seen link prediction on KGs, this problem may look familiar. Its standard benchmark is FB15k-237 \[25\], a slice of the Freebase general-knowledge graph with about 15,000 entities and 237 relation types, where a model learns one embedding per entity and relation and uses them to predict missing links. Two things make our problem different:

1. **Every building is a new graph.** The model must be inductive. It is trained on some buildings and then applied to buildings, entities and even relation names it has never seen, so it cannot learn a fixed embedding for each entity or relation.
2. **The target is a subgraph, not one link.** We want the nodes, edges and multi-hop path that the correct SPARQL query touches, so that an LLM can write that query.

Message passing fits this problem well. What makes an entity relevant is its multi-hop relations to the entities in the question. Names hide exactly these relations, and message passing is built to capture them. In BRIDGE, a GNN retrieves the question-specific subgraph and compiles it into executable query candidates, the LLM writes the final SPARQL query, and a SPARQL engine runs it on the full graph. GNN retrievers for LLMs already exist for general-domain KGs \[8, 9\]. We make retrieval work on building knowledge graphs the model has never seen.

Each RQ comes with what we measure:

1. **RQ1: Can a retriever trained on other buildings find what a question needs in a new building?** It should rank the nodes, edges and paths of the correct SPARQL query near the top of a building knowledge graph it has never seen, better than plain text similarity. We also ask which kind of model does this best.
2. **RQ2: Does the retrieved context help an LLM agent answer building questions correctly?** The agent answers by writing a SPARQL query and running it on the building knowledge graph; we score the rows it returns against the gold answer (Row-F1), with and without the retrieved context, for five LLMs.

For RQ1, we train several candidate retrievers with the same recipe and compare them without any LLM, step by step. We ask which candidate works best, which parts of it matter, how to train it, and how to turn its scores into query candidates. For RQ2, we give the selected retriever's context to five LLMs and measure answer quality on the Brick buildings of BuildingQA \[5\].

![Pipeline overview](figures/pipeline.png)

*Figure 2: The BRIDGE pipeline. Seeds from text similarity and question-aware relations ground the question in the graph (1-2), and conditional message passing scores its nodes, edges and paths (3). A beam search follows the edge scores to class paths, which are compiled into executed query candidates (4), from which an LLM agent writes and runs the final SPARQL query (5).*

## Dataset and Task

We train on Build2SPARQL \[10\], a public set of building knowledge graphs paired with natural-language questions and gold SPARQL queries, and evaluate end to end on BuildingQA \[5\]. Each Build2SPARQL query comes with 5 paraphrased questions, which always stay in the same split.

We split the data by building, not by question, so the test set measures how well a model transfers to buildings it has never seen. Near-duplicate buildings, whose sets of SPARQL queries (with variable names normalized) have a Jaccard similarity of at least 0.8, are grouped onto the same side of the split, exact duplicates are removed, and BLDG11 is held out because it is one of the BuildingQA evaluation buildings. Training uses 154 buildings and validation 9. All retrieval results in this post are on the 27 Brick test buildings of Build2SPARQL (743 queries, 3,715 questions). Build2SPARQL draws its buildings from several sources, and these 27 come from three of them, namely synthetic BuildGraph buildings (15), real buildings from the Mortar collection (10) and the reference models of the Brick repository (2).

Each building is stored as a Turtle file (.ttl), a text format for the Resource Description Framework (RDF), and we convert it into one PyG graph:

- **Nodes** are instances, ontology classes and literal attributes. Each node's feature is a 384-d MiniLM sentence embedding of its label and local name \[13\]. A literal becomes an attribute node with the text "predicate: value", so literal answers such as a sensor's unit can be retrieved.
- **Edges** are triples. Every relation type *r* gets an explicit inverse type *r⁻¹*, so messages can flow in both directions. Each relation type also carries a text embedding of its name.
- **Relations** also form a graph of their own, following ULTRA \[6\]. Two relation types are linked when they share a node (head–head, head–tail, tail–head or tail–tail). This lets the model reason about relations it has never seen.

The builder reads the Turtle file with pyoxigraph and returns the tensors PyG works with (`x`, `edge_index`, `edge_type`). Each kept literal becomes its own node, and every triple is added twice, once as relation type 2k and once reversed as its inverse type 2k+1:

```python
kept = kept_literals(abox)                          # literals kept per entity
for s in inst_ids:                                  # literal -> attribute node
    for p, v in kept.get(s, ()):
        a = attr_id(s, p, v)
        attr_ids.append(a)
        attr_text.append(f"{split_name(local_name(p))}: {v}")   # "predicate: value"
        attr_triples.append((s, p, a))

pid = {p: i for i, p in enumerate(preds)}           # predicate -> relation id
for s, p, o in triples + attr_triples:
    src.append(idx[s]); dst.append(idx[o]); rel.append(2 * pid[p])
edge_index = torch.tensor([src + dst, dst + src])   # every edge also reversed ...
edge_type = torch.tensor(rel + [r + 1 for r in rel])  # ... with its inverse type 2k+1
```

The relation graph links two relation types by how they meet at a shared node:

```python
def relation_graph(edge_index, edge_type):
    heads, tails = defaultdict(set), defaultdict(set)   # node -> relations leaving / entering it
    for s, d, r in zip(*edge_index.tolist(), edge_type.tolist()):
        heads[s].add(r); tails[d].add(r)
    meta = {k: set() for k in range(4)}  # 0 head-head, 1 head-tail, 2 tail-head, 3 tail-tail
    for v in set(heads) | set(tails):
        H, T = heads.get(v, ()), tails.get(v, ())
        meta[0] |= {(a, b) for a in H for b in H if a != b}
        meta[1] |= {(a, b) for a in H for b in T}
        meta[2] |= {(a, b) for a in T for b in H}
        meta[3] |= {(a, b) for a in T for b in T if a != b}
    pairs = [(a, b, k) for k, ps in meta.items() for a, b in sorted(ps)]
    src, dst, kind = zip(*pairs)
    return torch.tensor([src, dst]), torch.tensor(kind)   # relation-graph edge_index, edge_type
```

Supervision comes from the gold query. Running it on the graph tells us which nodes and edges it touches, which nodes are answers, and which class-level path it follows (for example `AHU → feeds → VAV → hasPoint → Temperature_Sensor`). These give us four training targets, namely node relevance, edge relevance, answer nodes and the gold path, which is ranked against up to 16 sibling paths with the same endpoints. No manual labeling is needed.

We also add long-path synthetic queries. 93% of the Build2SPARQL queries have one or two hops, while real facility questions often need four to seven hops and return literal columns. A model trained only on short queries never learns to propagate that far. For the final model we therefore mine synthetic queries from the *training* buildings. They include multi-column queries and long-path queries of 3-7 hops (chains and two-branch stars) with one to three literal columns, and we keep only those that return 1-2,000 rows when executed. Their question texts come from templates. This adds 7.8k training questions to the 22.6k executable Build2SPARQL ones.

We measure retrieval with three metrics, each computed per question on the test split and then averaged:

- **node R@10** is the share of gold nodes among the 10 top-scored nodes.
- **edge R@50** is the share of gold edges among the 50 top-scored edges, scored inside the 3-hop region around the top-64 nodes.
- **path Hit@1** is the share of questions whose gold class path is ranked first among up to 64 candidates.

For end-to-end evaluation, BuildingQA has 142 questions over 3 real Brick buildings (TUC, DFLEX and BLDG11). An answer is scored by Row-F1 between the agent's result table and the gold table.

## Methods

The retriever has two parts, a scorer that rates every node and edge of the building knowledge graph for the question and a generator that turns those scores into executable query candidates for the LLM agent. Whether the scorer should be learned at all, and which design works, is RQ1. So instead of committing to one model, we build a set of candidate retrievers and train them all the same way. We start with a short review of message passing, then describe the candidates, the output heads and loss they share, and how their scores become query candidates.

### GNN Basics: Message Passing

This is a quick review of how a GNN learns from a graph. If you already know message passing, you can skip this subsection.

A GNN learns a vector, or embedding, for every node that captures both its own features and its position in the graph. For us, a good embedding says how relevant a node is to the question.

A GNN layer updates these embeddings by message passing, in two steps:

1. Each neighbor *u* of node *v* sends *v* a message, computed from *u*'s current embedding by a small neural network. In a KG, the message also depends on the type of the edge, so a `feeds` edge sends a different message than a `hasPoint` edge.
2. Node *v* aggregates the messages from all of its neighbors (and usually its own) with a sum, mean or max, then passes the result through a linear layer and a nonlinearity to get its new embedding.

Stacking layers widens what a node sees. One layer lets a node see its direct neighbors, and *L* layers let information travel *L* hops. After 3 layers, a temperature sensor's embedding can reflect its VAV and the AHU that feeds that VAV, which is the kind of multi-hop chain our questions follow.

The learned candidates below differ in how messages are computed and aggregated and, most importantly, in when the GNN sees the question. An *encode-then-match* GNN embeds the graph once, without the question, and matches the embeddings against the question only in the output heads. A *question-conditioned* (QC) GNN injects the question at the start, so every node state answers "how relevant am I to *this* question?". Among our candidates, a multilayer perceptron (MLP), a graph convolutional network (GCN) and CompGCN \[11\] are encode-then-match, while NBFNet-QC, built on Neural Bellman-Ford Networks (NBFNet) \[7\], and CompGCN-QC are question-conditioned. Figure 3 contrasts the two on the example of Figure 1.

![Encode-then-match vs question-conditioned message passing](figures/conditioning.png)

*Figure 3: Where the question enters (schematic). Left: an encode-then-match GNN (MLP, GCN, CompGCN) computes node states once per building, so look-alikes such as VAV-201 and VAV-202 get nearly the same state and only the heads see the question. Right: a question-conditioned GNN (NBFNet-QC, CompGCN-QC) seeds the nodes that match the question and conditions every relation on it, so the path to the answer lights up.*

### Candidate Retrievers

The candidates range from no learning at all to full question conditioning. The untrained baseline, Text-kNN, is a k-nearest-neighbor (kNN) search that ranks nodes by the cosine similarity of their text embeddings to the question. All learned candidates share the same output heads, losses, training data and budget, so only the encoder changes.

*Table 1: Candidate retrievers, from no learning to full question conditioning.*

| candidate | learned | message passing | question-conditioned |
| --- | :-: | --- | :-: |
| Text-kNN | no | none: cosine similarity between the question and the text embeddings | – |
| MLP | yes | none: node text only | no |
| GCN | yes | 6 layers, relation types ignored | no |
| CompGCN \[11\] | yes | relational, 2 or 6 layers | no |
| CompGCN-QC | yes | relational, CompGCN layer | yes |
| NBFNet-QC | yes | relational, NBFNet-style layer \[7\] | yes |

In the equations below, x\_v is node v's text embedding, t\_r is relation r's text embedding, q is the question embedding and d = 64.

### Encode-then-Match Candidates: MLP, GCN and CompGCN

CompGCN \[11\] is a standard relational GNN for KGs. Each message *composes* the neighbor's state with the relation embedding by element-wise multiplication (Eq. 1). Messages are averaged separately over forward edges, inverse edges and a self-loop (Eq. 2), and each node gets a residual update (Eq. 3):

```math
\phi(h, z) = h \odot z
```

```math
m_v^{(\ell)} = \tfrac{1}{3}\Big[\mathrm{mean}_{(u,r)\in\mathcal{N}^{\rightarrow}(v)} W_O\,\phi(h_u^{(\ell)}, z_r^{(\ell)}) + \mathrm{mean}_{(u,r)\in\mathcal{N}^{\leftarrow}(v)} W_I\,\phi(h_u^{(\ell)}, z_r^{(\ell)}) + W_S\,\phi(h_v^{(\ell)}, z_{\text{self}}^{(\ell)})\Big]
```

```math
h_v^{(\ell+1)} = h_v^{(\ell)} + \mathrm{Dropout}\big(\mathrm{GELU}(\mathrm{LayerNorm}(m_v^{(\ell)}))\big)
```

Here node states start from text, h\_v^(0) = W\_x x\_v, and so do relations, z\_r^(0) = W\_t t\_r. Nothing in the encoder depends on q. The graph is encoded once, and the question is matched against the node states only in the output heads. This is what makes these candidates encode-then-match. The GCN is a simpler version that ignores relation types, and the MLP reads only each node's own text, with no message passing. Together they show what graph structure and relation types add before the question enters.

### Question-Conditioned Candidates: NBFNet-QC and CompGCN-QC

NBFNet \[7\] is conditioned on the query by design. For a query (h, r, ?), it starts message passing from the head entity h alone and makes every relation embedding depend on the query relation r, so every node state is relative to that query. NBFNet-QC keeps this design but conditions on the question text instead of an entity and a relation, so it computes every node state *relative to the question*:

1. With soft seeding, the 32 nodes most similar to the question get the question as their starting state, weighted by a learned gate, and all other nodes start at zero.

```math
a_v(q) = \sigma\!\left(\frac{\cos(q, x_v)}{\tau} + b\right)\mathbb{1}[v \in \text{top-32}], \qquad h_v^{(0)} = a_v(q)\, W_0\, q
```

In code, the gate is a sigmoid of the cosine, masked to the top 32 nodes:

```python
def seed(self, q, x):
    cos = q @ x.t()                                     # [B, N]
    a = torch.sigmoid(cos / self.log_tau.exp() + self.bias)
    top = cos.topk(min(32, x.size(0)), dim=1).indices
    mask = torch.zeros_like(a).scatter_(1, top, 1.0)
    return a * mask                                     # h0 = a[..., None] * W0(q)[:, None]
```

2. For question-conditioned relations, a relation GNN over the relation graph, as in ULTRA \[6\], gives each relation an embedding that depends on the question. Relations whose names match the question are initialized with it, and no relation is looked up in a table, so unseen relation names are handled:

```math
g_r^{(0)}(q) = \sigma\!\left(\frac{q^\top t_r}{\tau'} - 2\right) W_q\, q + W_t\, t_r
```

3. **Conditional message passing**, 6 layers, with a skip back to the seed states:

```math
h_v^{(\ell+1)} = h_v^{(\ell)} + \mathrm{Dropout}\Big(\mathrm{ReLU}\Big(\mathrm{LayerNorm}\Big(W \sum_{(u,r)\in\mathcal{N}(v)} h_u^{(\ell)} \odot z_r^{(\ell)}(q) + h_v^{(0)}\Big)\Big)\Big)
```

After L layers, a node's state summarizes the question-weighted paths that reach it from the seeds. This is exactly what retrieval needs, since edges on the gold query's path should light up and others should stay dark.

CompGCN-QC separates the effect of question conditioning from the effect of the layer. It keeps NBFNet-QC's soft seeding and question-conditioned relation GNN and swaps only the entity layers for the CompGCN layer above. Two comparisons follow:

*Table 2: What the two CompGCN comparisons test.*

| comparison | what differs | what it tests |
| --- | --- | --- |
| CompGCN-QC vs CompGCN | conditioning on q | does conditioning matter? |
| CompGCN-QC vs NBFNet-QC | the message-passing layer | does the layer type matter? |

### Output Heads and Loss

Every learned candidate uses the same heads. Node and answer scores come from MLPs over \[h\_v ‖ W'\_x x\_v ‖ W'\_q q\]. Edge scores come from an MLP over \[h\_s ‖ z\_r ‖ h\_t\]. A class path is scored by pooling its edge representations and comparing them with W\_p q, with an InfoNCE (information noise-contrastive estimation) loss that ranks the gold path above its siblings:

```math
\mathcal{L} = \mathcal{L}_{\text{node}} + \mathcal{L}_{\text{edge}} + 0.5\,\mathcal{L}_{\text{path}} + 0.5\,\mathcal{L}_{\text{ans}}
```

The node, edge and answer terms are binary cross-entropy with positives up-weighted, because gold sets are tiny.

### From Retriever Scores to Query Candidates

An LLM cannot use a ranked list of node scores directly. It needs something closer to a query. So we turn the retriever's scores into executable query candidates. The same procedure runs on top of any candidate retriever:

1. A beam search starts from the 10 best-scored instances and extends paths one edge at a time, up to 7 hops, keeping the 16 best partial paths and scoring each extension with the edge head. Only the 3,000 best-scored instances may be visited, which keeps the search cheap on large buildings.
2. Each instance path is lifted to a class-level path (`VAV-201 → feeds → Room 201` becomes `brick:VAV → brick:feeds → brick:HVAC_Zone`), deduplicated, and compiled into a SPARQL query with one variable per class.
3. Each query is executed on the building. Candidates that return rows are shown to the agent with their row count, three sample rows and an attribute menu per variable, which lists the literal attributes present on the returned entities (units, names, setpoint values), ranked by the answer head.

The agent can copy a candidate, extend it or ignore it. Together with a class-level schema skeleton of the whole building (every class-level step with its count), this forms the context block, about 3.7k tokens per question.

## Implementation

NBFNet-QC's entity layer is a subclass of PyG's `MessagePassing`, and edge scoring uses PyG's subgraph utilities. The CompGCN baseline layer is written with plain index operations instead, so that one layer runs on both a shared graph encoding and per-question states. Here are the key pieces:

The conditional message-passing layer subclasses `MessagePassing`. Node states have shape \[B, N, d\], one copy of the graph per question in the batch. Setting `node_dim=1` tells PyG to propagate along the node axis, so a single `propagate` call serves all B questions at once.

```python
class ConditionalConv(MessagePassing):
    def __init__(self, d, dropout=0.1):
        super().__init__(aggr="add", node_dim=1)   # states are [B, N, d]
        self.ln, self.lin = nn.LayerNorm(d), nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, h0, edge_index, edge_type, rel_emb):
        agg = self.propagate(edge_index, x=h, edge_type=edge_type, rel_emb=rel_emb)
        return self.drop(F.relu(self.ln(self.lin(agg) + h0))) + h

    def message(self, x_j, edge_type, rel_emb):
        return x_j * rel_emb[:, edge_type]          # question-specific relation per edge
```

The CompGCN layer handles both a shared graph encoding \[N, d\] and per-question states \[B, N, d\]. Direction comes from edge-type parity, because every forward type 2k has an inverse type 2k+1, and `scatter_mean` is a small helper that averages messages per target node with `index_add_`:

```python
def forward(self, h, z, z_self, src, dst, rel, fwd):
    n = h.size(-2)
    msg = self.phi(h[..., src, :], z[..., rel, :])      # compose neighbor with relation
    m_out = self.w_out(scatter_mean(msg[..., fwd, :], dst[fwd], n))
    m_in  = self.w_in(scatter_mean(msg[..., ~fwd, :], dst[~fwd], n))
    m_self = self.w_self(self.phi(h, z_self.expand_as(h)))
    h = self.drop(F.gelu(self.norm((m_out + m_in + m_self) / 3))) + h
    return h, self.w_rel(z), self.w_rel(z_self)
```

Scoring edges in a local region uses `torch_geometric.utils.k_hop_subgraph`. Edges are scored only within 3 hops of the 64 top-scored nodes, which keeps the edge loss cheap on large buildings:

```python
top = node_logit.topk(min(64, node_logit.numel())).indices
_, _, _, edge_mask = k_hop_subgraph(top, 3, g["edge_index"], num_nodes=g["x"].size(0))
```

For training, every encoder shares one loop with batches of 16 questions from the same building, AdamW (learning rate 5e-4, weight decay 1e-4), gradient clipping at 1.0 and early stopping with patience 3. For the final model, early stopping combines validation path Hit@10, answer F1 on synthetic questions and path Hit@10 on questions with four or more hops, so the selected checkpoint is not tuned to short queries. The final model is then fine-tuned on the Brick training buildings (learning rate 2e-4).

## Retriever Evaluation

This section answers RQ1 in four steps, each building on the previous one. Steps 1-3 need no LLM; Step 4 adds the agent.

### Step 1: Does a learned retriever beat text similarity, and which one?

We retrained every candidate from scratch in one shared training harness (base training data, no synthetic queries, no Brick fine-tuning), 3 seeds each, and evaluated it on the 27 Brick test buildings.

*Table 3: Retrieval on the 27 Brick test buildings (shared harness, mean ± standard deviation (s.d.) over 3 seeds).*

| candidate | question-conditioned | node R@10 | edge R@50 | path Hit@1 |
| --- | :-: | --: | --: | --: |
| Text-kNN (untrained) | – | 0.763 | 0.612 | 0.447 |
| MLP (node text) | no | 0.701 ± .121 | 0.551 ± .013 | 0.780 ± .060 |
| GCN, no relation types (6 layers) | no | 0.855 ± .036 | 0.574 ± .002 | 0.822 ± .030 |
| CompGCN (2 layers) | no | 0.892 ± .035 | 0.568 ± .006 | **0.883 ± .025** |
| CompGCN (6 layers) | no | 0.770 ± .065 | 0.570 ± .011 | 0.763 ± .062 |
| CompGCN-QC (6 layers) | yes | **0.957 ± .008** | **0.960 ± .003** | 0.877 ± .009 |
| NBFNet-QC (6 layers) | yes | 0.945 ± .013 | 0.944 ± .008 | 0.847 ± .013 |

1. **Learning helps paths, but only question conditioning helps edges.** Every learned candidate ranks class paths far better than text similarity (path Hit@1 0.76-0.88 vs 0.45). For edges, the encode-then-match candidates (edge R@50 0.55-0.57) fall *below* untrained Text-kNN (0.61), because their edge scores see the question only through which nodes enter the candidate region. Conditioning the same CompGCN layer on the question raises edge R@50 to 0.96. Edges matter most downstream, because the beam search that builds query candidates follows edge scores.
2. **Once conditioned, the layer type matters little.** CompGCN-QC is 1-3 points ahead of NBFNet-QC, which has 24% fewer parameters (308k vs 382k), and both are far ahead of every encode-then-match candidate. We carry NBFNet-QC forward with the full training recipe below.
3. **Depth hurts without conditioning and helps with it.** CompGCN without the question loses about 12 points of node R@10 going from 2 to 6 layers, likely from over-smoothing. With the question, extra layers carry its signal further from the seeds.
4. **Top-1 path ranking alone is a weak signal.** The 2-layer CompGCN has the best path Hit@1 (0.883) while finding only 57% of the gold edges, which is what query construction needs.

### Step 2: What inside NBFNet-QC matters?

Each row removes one part of NBFNet-QC and retrains it (single seed, base training data, Brick test buildings), so absolute numbers differ slightly from Step 1.

*Table 4: NBFNet-QC ablations (single seed, Brick test buildings).*

| variant | node R@10 | edge R@50 | path Hit@1 |
| --- | --: | --: | --: |
| **default** (d = 64, 6 + 6 layers, λ\_path = 0.5) | 0.965 | 0.957 | 0.869 |
| hard seeding (top-32 seeds, no learned gate) | 0.940 | 0.936 | 0.779 |
| no relation graph (learned relation table) | 0.936 | 0.943 | 0.830 |
| no path loss | 0.931 | 0.934 | 0.400 |

- **The path loss is essential.** Without it, path Hit@1 falls from 0.87 to 0.40, even though node and edge recall barely move. The InfoNCE term is what teaches the model to prefer the right relation chain among plausible alternatives.
- **Soft seeding and the relation graph each add 4-9 points** of path Hit@1. The relation graph matters because test buildings use relation names rare in training, for which a learned table has no good embedding. Width and depth matter little, since d = 128, 4 entity layers or λ\_path = 1.0 all stay within about one point of the default.

### Step 3: How to train the final model?

For the final model we add the long-path synthetic queries to training. They barely change the metrics above, because the test queries are mostly 1-2 hops, but they are what lets the beam reach 4-7-hop candidates in Step 4. This model is the retriever used in every result below.

### Step 4: Which retriever should drive the beam search?

What the agent actually receives are executed query candidates, so the last step compares retrievers on those candidates and on the answers the agent builds from them. We built 45 BuildingQA-like development questions (4-7 hops, literal columns) from the Brick *test* buildings of the Build2SPARQL split. Every row uses the same agent, LLM (GPT-OSS 120B), schema skeleton, beam search (width 16, up to 7 hops), SPARQL compilation and attribute menus; only the scorer that drives the beam changes, and every context is about 3k tokens.

We report two coverage metrics, which need no LLM. Single coverage is the share of questions where one candidate contains every class-level step of the gold query, and step recall is the share of gold steps found in any candidate. Row-F1 is the agent's answer quality (mean ± s.d. over 3 runs), and W / L / T counts the questions where a retriever's mean Row-F1 is higher than, lower than or within ±0.05 of NBFNet-QC's. *CompGCN + question* is the encode-then-match CompGCN from Step 1 with the question added to its edge head; it is not CompGCN-QC.

*Table 5: Retriever selection on 45 Brick development questions. Coverage needs no LLM; Row-F1 uses the agent with GPT-OSS 120B.*

| retriever | question enters | single | step recall | Row-F1 | W / L / T vs. NBFNet-QC |
| --- | --- | --: | --: | --: | --: |
| Text-kNN (untrained) | text similarity only | 0.356 | 0.733 | 0.829 ± .040 | 8 / 11 / 26 |
| CompGCN | node and answer heads | 0.089 | 0.511 | 0.786 ± .029 | 6 / 12 / 27 |
| CompGCN + question | node, answer and edge heads | **0.511** | **0.829** | 0.823 ± .037 | 8 / 10 / 27 |
| NBFNet-QC | seeding, relations, all layers | 0.400 | 0.752 | **0.840 ± .007** | – |

- **Without the question in edge scoring, the beam collapses.** CompGCN whose edge head never sees the question builds a full gold query for only 9% of questions; adding the question to its edge head lifts it to 51%.
- **Coverage is not the whole story.** CompGCN + question reaches the highest coverage, but coverage only says whether the right query is *somewhere* in the context; Row-F1 measures whether the agent finds and uses it. Its answers are slightly worse than NBFNet-QC's (0.823 vs 0.840).
- **NBFNet-QC gives the best and the most stable answers.** It has the highest mean Row-F1 (0.840), varies least across runs (s.d. 0.007 vs 0.029-0.040), and every other retriever loses more questions to it than it wins. The margins over Text-kNN and CompGCN + question are small, within their run-to-run spread; only plain CompGCN is clearly worse (0.786).

We select NBFNet-QC. On 45 questions the differences are small, but it is the best on average and the most reliable from run to run.

The selected retriever is therefore NBFNet-QC, trained with long-path synthetic queries, with its query candidates as the agent's context.

## Results: Question Answering on the BuildingQA Benchmark

This section answers RQ2, whether the retriever leads to better answers. We give the agent four different contexts and keep everything else fixed.

The agent is adapted from BrickQA \[4\]. Where BrickQA places raw triples in the prompt, ours receives the context block below. Each question goes through a query decomposer, a ReAct loop \[21\] with a SPARQL tool (Oxigraph), a SPARQL fixer and a projection refiner. Only the context block changes between runs:

*Table 6: The four contexts given to the agent.*

| context | what the agent receives |
| --- | --- |
| **No context** | nothing beyond the question |
| **Text-kNN triples** | triples retrieved by text similarity to the question |
| **Skeleton** | the schema skeleton only |
| **Skeleton + GNN** | the schema skeleton plus NBFNet-QC's query candidates with attribute menus |

![BuildingQA Row-F1 for 5 LLMs × 4 contexts, three Brick buildings, mean of 3 runs](figures/buildingqa_rowf1.png)

*Figure 4: Row-F1 of five LLMs under four contexts on the three BuildingQA Brick buildings (142 questions, mean of 3 runs). A small dot inside a large one ties Skeleton + GNN.*

*Table 7: Row-F1 on the three BuildingQA Brick buildings (142 questions, question-weighted, mean of 3 runs).*

| LLM | No context | Text-kNN triples | Skeleton | Skeleton + GNN |
| --- | --: | --: | --: | --: |
| Gemini 2.5 Flash | 0.484 | 0.515 | 0.502 | **0.582** |
| Gemini 4 Hydrogen | 0.612 | 0.601 | **0.639** | 0.636 |
| GPT-OSS 120B | 0.458 | 0.495 | 0.503 | **0.588** |
| Nemotron Super 3 | 0.296 | 0.329 | 0.350 | **0.386** |
| Qwen 3.8 Flash Next | 0.535 | 0.579 | 0.576 | **0.580** |

Five patterns stand out in Table 7:

- **Skeleton + GNN vs Skeleton isolates the GNN's contribution**, because both include the skeleton. The GNN's query candidates add +0.080 for Gemini 2.5 Flash and +0.085 for GPT-OSS 120B, the largest gains in the table.
- **The gain is largest for LLMs that cannot find the query structure from the schema alone.** Gemini 2.5 Flash and GPT-OSS 120B reach only about 0.50 with the skeleton, but they can follow a good candidate. With the GNN context both overtake Qwen 3.8 Flash Next.
- **The strongest LLM does not need the candidates.** Gemini 4 Hydrogen is as good with the skeleton alone (0.639 vs 0.636, within run-to-run noise). It finds the grounding on its own.
- **Text similarity is not enough.** Text-kNN triples never match Skeleton + GNN, so the gain comes from what the GNN retrieves, not from adding graph text to the prompt.
- **The largest graph benefits most.** With Gemini 2.5 Flash, the query candidates raise BLDG11, the largest of the three graphs, from 0.344 (Skeleton) to 0.442.

We now compare the complete system with published systems. With Gemini 2.5 Flash, BRIDGE (the agent with the NBFNet-QC retriever and the Skeleton + GNN context) reaches a Row-F1 of 0.582 over the three Brick buildings at about $0.008 per question. The best published Brick system, BrickQA with 5,000 raw triples in the prompt (BrickQA-5000T), is slightly higher overall (0.597) at three times the cost.

![Row-F1 by building for BRIDGE and published systems](figures/buildingqa_baselines.png)

*Figure 5: Row-F1 per BuildingQA Brick building, ordered by graph size, and over all three (question-weighted). All systems use Gemini 2.5 Flash except BrickTrace (Gemini 2.5 Pro); published numbers from \[4, 12\].*

Small graphs fit in the prompt; real buildings do not. Figure 5 and Table 8 break the scores down by building. DFLEX (629 triples) and TUC (1,855) are small enough that 5,000 triples cover the whole graph, and for them putting the graph in the prompt is already known to work, since BrickQA's scores on these two buildings rise with the number of triples it is given, up to 0.989 on TUC \[4\]. BRIDGE still edges it on DFLEX (0.692 vs 0.676); the overall gap comes from TUC. Real buildings, however, can have tens of thousands of triples. The BLDG11 file has 62,578 (8,618 without the embedded Brick ontology), and Gates, our case study, has 56,270 that all describe the building, so 5,000 raw triples cover less than a tenth of either file. This is where BRIDGE pays off. On BLDG11 it reaches 0.442 Row-F1, ahead of every published system (BrickQA-5000T 0.405, BrickTrace 0.270, ReAct-5000T 0.238), with a context of about 3.7k tokens instead of the raw graph.

*Table 8: Row-F1 per BuildingQA Brick building, ordered by size, and cost per question. All systems use Gemini 2.5 Flash except BrickTrace (Gemini 2.5 Pro); published numbers from \[4, 12\].*

| system | LLM | DFLEX<br>629 triples | TUC<br>1,855 triples | BLDG11<br>62,578 triples | $ / question |
| --- | --- | --: | --: | --: | --: |
| ReAct-5000T \[4, 21\] | Gemini 2.5 Flash | 0.593 | 0.710 | 0.238 | 0.015 |
| BrickQA-100T \[4\] | Gemini 2.5 Flash | 0.472 | 0.933 | 0.361 | 0.005 |
| BrickQA-5000T \[4\] | Gemini 2.5 Flash | 0.676 | **0.989** | 0.405 | 0.026 |
| BrickTrace \[12\] | Gemini 2.5 Pro | 0.528 | 0.500 | 0.270 | – |
| **BRIDGE** | Gemini 2.5 Flash | **0.692** | 0.806 | **0.442** | **0.008** |

## Case Study: The Gates Computer Science Building

BuildingQA tells us how BRIDGE does on benchmark graphs. To see it on a real building, we use one we have access to, the Gates Computer Science Building at Stanford University. Gates was never used for training, validation or model selection, so it is an unseen building in the same sense as the test split.

### The Building

The Gates Computer Science Building (Figure 6) is an office and educational building located in Stanford, California, USA, which falls within climate zone 3C (warm-marine) as defined in Standard 169 of the American Society of Heating, Refrigerating and Air-Conditioning Engineers (ASHRAE) \[14\]. It has six stories including a basement and a gross floor area of 14,075 m², holding offices, meeting rooms and classrooms. The building is served by three vertical AHUs, with space cooling provided by chilled water delivered through an underground piping network from the campus plant. The AHUs supply air to 384 VAV boxes, each with a hot-water reheat coil, and two fan coil units serve individual rooms. A fourth unit (AHU 4) appears only in the BAS exports, and the server rooms are cooled by a separate chilled-water load.

<p align="center"><img src="figures/case-study-building.png" alt="The Gates Computer Science Building at Stanford" width="420"></p>

*Figure 6: The Gates Computer Science Building, Stanford University. Photo: Bohao Zhao, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Gates_Computer_Science_Building_-_panoramio.jpg).*

### The Brick Graph

We built the Gates graph in Brick 1.4 from its BAS exports, floor plans and utility meter data. Every point is linked to the column of the BAS time series it comes from, so a query can lead straight from "which sensor?" to "where is its data?".

*Table 9: The Gates Brick graph.*

| | Gates (Brick) |
| --- | --- |
| Turtle file | 2.65 MB, 53,611 lines |
| Triples | 56,270 |
| Typed entities | 10,942, across 47 classes and 31 predicates |
| Spaces | 6 floors, 48 spaces, 392 HVAC zones |
| Equipment | 4 AHUs (supply and return fans, chilled-water coils, economizer dampers), 384 VAV boxes, 2 fan coil units, chilled- and hot-water systems, 3 utility meters |
| Points | 3,087 sensors, setpoints and commands, each with a time-series reference (3,094 references into 12 BAS files) |
| PyG graph | 35,248 nodes (11,367 entities, 23,785 literal attributes, 96 classes), 56,340 triples as edges, 30 relation types |

Gates is much larger than anything in BuildingQA. Its PyG graph has about six times as many nodes and edges as the PyG graph of BLDG11 (5,712 nodes and 8,693 triples as edges, built the same way from the 8,618 triples left when the embedded Brick ontology is removed from its 62,578), the largest BuildingQA graph and the one where the query candidates helped most. Most of the size comes from repetition, as every VAV box carries the same pattern of a zone, a reheat coil and about eight points. A question about one box therefore has hundreds of near-identical neighborhoods to choose from, which is exactly where finding the right subgraph matters.

Figure 7 collapses the graph to its classes. The repetition is easy to see there. The AHUs feed 384 VAV boxes, and each box has a reheat coil, feeds one HVAC zone and sits on a floor, so every relation of that pattern carries hundreds of triples.

![The Gates Brick graph at the class level](figures/gates_schema.png)

*Figure 7: The Gates Brick graph at the class level, with instances per class and triples per relation. Blue: the VAV pattern repeated 384 times; points are omitted.*

### Interactive Demo

We wrapped BRIDGE's retriever in a small web demo over the Gates graph, with GPT-OSS 120B as the LLM. For each question:

1. NBFNet-QC scores the Gates graph against the question, and the beam search turns the scores into query candidates (up to 7 hops), each executed on the graph and shown with its attribute menus.
2. One LLM call writes the SPARQL query from the schema skeleton and these candidates, i.e. the Skeleton + GNN context. The query runs on the Gates graph with the Brick ontology in Oxigraph. Only if it fails or returns nothing does a second call repair it.
3. A last LLM call turns the first result rows into one or two plain sentences for the facility manager.

A graph view lets the user search for any entity (for example `AHU 2` or `VAV 3-289-B`) and browse its neighborhood in Brick terms, along the HVAC topology, or at the schema level.

![Asking the Gates graph a question in the demo](figures/gates_demo.gif)

*Figure 8: The demo answering "How many VAV boxes does each AHU feed?" on the Gates graph with GPT-OSS 120B. The card shows the answer, the result rows, the SPARQL query (collapsed) and the time per stage: 0.7 s for GNN retrieval and 3.1 s in total. The wait for the answer is shortened in the GIF.*

## Conclusion

We asked two RQs at the start.

**RQ1: Can a retriever trained on other buildings find what a question needs in a new building?** Yes, as long as the question enters message passing. Every learned retriever ranks class paths better than text similarity, but only the question-conditioned ones also find the edges a query needs, 96% of them against 61% for text similarity. Which relational layer carries the question matters much less. Training choices still count. The path loss, soft seeding, the relation graph and long-path synthetic queries all go into the final retriever, NBFNet-QC.

**RQ2: Does the retrieved context help an LLM agent answer building questions correctly?** Yes, for LLMs that cannot work out the query structure from the schema alone. For Gemini 2.5 Flash and GPT-OSS 120B, the retrieved query candidates raise Row-F1 by about 0.08, while the strongest LLM we tried does just as well without them. Triples retrieved by text similarity do not give the same gain, so it is the retrieval, not more graph text, that helps. As a complete system, BRIDGE comes close to the best published Brick system at a third of its cost, and pulls ahead on the largest graph, where the graph no longer fits in the prompt.

Our study has limitations. BuildingQA has only 3 Brick buildings, so per-building numbers are noisy. The beam builds only chain-shaped candidates; a schema-level query-graph decoder we tried for stars and constants raised candidate coverage but not answer accuracy on Brick, so we left it out. SPARQL modifiers (FILTER, aggregation, UNION, OPTIONAL; about 10% of questions) are hard for every learned retriever. The development questions are mined from graphs and may differ from how facility managers phrase questions.


## References

1. G. P. Henze, K. J. Kircher, J. E. Braun. Why has advanced commercial HVAC control not yet achieved its promise? *J. Building Performance Simulation*, 2024.
2. M. Pritoni et al. Metadata schemas and ontologies for building energy applications: a critical review and use case analysis. *Energies*, 2021.
3. B. Balaji et al. Brick: towards a unified metadata schema for buildings. *BuildSys*, 2016.
4. Y.-D. Ko, H. E. Jung, M. Pritoni, R. Jain. BrickQA: bridging the semantic gap in building operations with dynamic graph exploration. *BuildSys*, 2026.
5. O. B. Mulayim et al. BuildingQA: a benchmark for natural language question answering over building knowledge graphs. *BuildSys*, 2025.
6. M. Galkin, X. Yuan, H. Mostafa, J. Tang, Z. Zhu. Towards foundation models for knowledge graph reasoning (ULTRA). *ICLR*, 2024.
7. Z. Zhu, Z. Zhang, L.-P. Xhonneux, J. Tang. Neural Bellman-Ford networks. *NeurIPS*, 2021.
8. C. Mavromatis, G. Karypis. GNN-RAG: graph neural retrieval for efficient LLM reasoning on knowledge graphs. *Findings of ACL*, 2025.
9. L. Luo et al. GFM-RAG: graph foundation model for retrieval augmented generation. *NeurIPS*, 2025.
10. W. Jung. Build2SPARQL: a large-scale text-to-SPARQL benchmark dataset for building knowledge graph querying. arXiv:2610.00224, 2026.
11. S. Vashishth, S. Sanyal, V. Nitin, P. Talukdar. Composition-based multi-relational graph convolutional networks. *ICLR*, 2020.
12. W. Jung. BrickTrace: separating ontology reasoning from building grounding in knowledge graph question answering. *ACM Sustainability Week*, 2026.
13. W. Wang et al. MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained transformers. *NeurIPS*, 2020.
14. ASHRAE. ANSI/ASHRAE Standard 169-2025: Climatic data for building design standards. ASHRAE, 2025.
15. Y. Lan, G. He, J. Jiang, J. Jiang, W. X. Zhao, J.-R. Wen. A survey on complex knowledge base question answering: methods, challenges and solutions. *IJCAI*, 2021.
16. H. Sun, B. Dhingra, M. Zaheer, K. Mazaitis, R. Salakhutdinov, W. W. Cohen. Open domain question answering using early fusion of knowledge bases and text. *EMNLP*, 2018.
17. P. Sen, A. Oliya, A. Saffari. Expanding end-to-end question answering on differentiable knowledge graphs with intersection. *EMNLP*, 2021.
18. W.-t. Yih, M.-W. Chang, X. He, J. Gao. Semantic parsing via staged query graph generation: question answering with knowledge base. *ACL*, 2015.
19. X. Ye, S. Yavuz, K. Hashimoto, Y. Zhou, C. Xiong. RNG-KBQA: generation augmented iterative ranking for knowledge base question answering. *ACL*, 2022.
20. S. Xu, S. Liu, T. Culhane et al. Fine-tuned LLMs know more, hallucinate less with few-shot sequence-to-sequence semantic parsing over Wikidata. *EMNLP*, 2023.
21. S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, Y. Cao. ReAct: synergizing reasoning and acting in language models. *ICLR*, 2023.
22. J. Sun, C. Xu, L. Tang, S. Wang et al. Think-on-Graph: deep and responsible reasoning of large language model on knowledge graph. *ICLR*, 2024.
23. S. Liu, S. Semnani, H. Triedman, J. Xu et al. SPINACH: SPARQL-based information navigation for challenging real-world questions. *Findings of EMNLP*, 2024.
24. G. Xiong, J. Bao, W. Zhao. Interactive-KBQA: multi-turn interactions for knowledge base question answering with large language models. *ACL*, 2024.
25. K. Toutanova, D. Chen. Observed versus latent features for knowledge base and text inference. *Workshop on Continuous Vector Space Models and their Compositionality*, 2015.

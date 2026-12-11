"""Encode-then-match baselines and CompGCN-QC (blog: "Retriever comparison", Table 3, Figure 3).

retriever.model.ContextGNN (NBFNet-QC) runs question-conditioned message passing: the question is injected at
the soft seeds and every node state is relative to it, shape [B, N, d]. The encode-then-match baselines below run
one encoder per graph (shape [N, d]) and meet the question only in the heads. Heads, losses, data and training
budget are shared with ContextGNN, so a difference in results comes from the encoder.

Encoders (all inductive: no node-ID or relation-ID parameters):
  compgcn  CompGCN (Vashishth et al., ICLR 2020), composition-based relational message passing:
           h_v' = h_v + drop(GELU(LN( mean_{u->v fwd} W_O phi(h_u, z_r)
                                         + mean_{u->v inv} W_I phi(h_u, z_r)
                                         + W_S phi(h_v, z_self) ) / 3)),   z_r' = W_rel z_r
           phi = mult | sub; z_r^0 = Linear(text(r)). The graph stores an inverse edge (type 2k+1) for every
           forward edge (type 2k), so direction is the edge-type parity.
  gcn      Same layer with phi(h, z) = h: relation types ignored, direction kept (W_O / W_I).
  mlp      No message passing: node text + node kind only.

CompGCNQC is the question-conditioned counterpart of compgcn. It keeps ContextGNN's soft seeding and
RelationGNN and replaces only the entity layer (ConditionalConv) with the CompGCN layer, so comparing it with
ContextGNN isolates the layer and comparing it with compgcn isolates question conditioning.

Written by Vaishnavi Thumuganti for an earlier version of this code (the kgctx package) and ported to retriever/.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from retriever.model import ContextGNN, RelationGNN, load_model, mlp


def scatter_mean(src, index, n):
    """Mean of src rows grouped by index along the node axis; src is [E, d] or [B, E, d]."""
    dim = src.dim() - 2
    shape = list(src.shape); shape[dim] = n
    out = torch.zeros(shape, dtype=src.dtype, device=src.device).index_add_(dim, index, src)
    cnt = torch.zeros(n, dtype=src.dtype, device=src.device).index_add_(
        0, index, torch.ones_like(index, dtype=src.dtype))
    return out / cnt.clamp(min=1).unsqueeze(1)


class CompGCNLayer(nn.Module):
    def __init__(self, d, comp="mult", use_rel=True, dropout=0.1):
        super().__init__()
        self.comp, self.use_rel = comp, use_rel
        self.w_out = nn.Linear(d, d, bias=False)
        self.w_in = nn.Linear(d, d, bias=False)
        self.w_self = nn.Linear(d, d, bias=False)
        self.w_rel = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def phi(self, h, z):
        if not self.use_rel:
            return h
        return h * z if self.comp == "mult" else h - z

    def forward(self, h, z, z_self, src, dst, rel, fwd):
        """h: [N, d] (encode-then-match) or [B, N, d] (question-conditioned, z then [B, R, d])."""
        n = h.size(-2)
        msg = self.phi(h[..., src, :], z[..., rel, :])
        if h.dim() == 2:
            m_out = scatter_mean(self.w_out(msg[fwd]), dst[fwd], n)
            m_in = scatter_mean(self.w_in(msg[~fwd]), dst[~fwd], n)
        else:  # W is linear, so mean-then-W equals W-then-mean and avoids a [B, E, d] matmul
            m_out = self.w_out(scatter_mean(msg[:, fwd], dst[fwd], n))
            m_in = self.w_in(scatter_mean(msg[:, ~fwd], dst[~fwd], n))
        m_self = self.w_self(self.phi(h, z_self.expand_as(h)))
        h = self.drop(F.gelu(self.norm((m_out + m_in + m_self) / 3))) + h
        return h, self.w_rel(z), self.w_rel(z_self)


def _heads(m, d, txt_dim, dropout):
    """Node, answer, edge and path heads, identical to retriever.model.ContextGNN."""
    m.xproj = nn.Linear(txt_dim, d)
    m.qproj = nn.Linear(txt_dim, d)
    m.node_head = mlp(3 * d, 2 * d, 1, dropout)
    m.ans_head = mlp(3 * d, 2 * d, 1, dropout)
    m.edge_mlp = mlp(3 * d, 2 * d, d, dropout)
    m.edge_out = nn.Linear(d, 1)
    m.path_q = nn.Linear(txt_dim, d)


def _read_out(m, h, w, g, q):
    x = g["x"].float()
    B, N = q.size(0), x.size(0)
    xq = m.xproj(x).unsqueeze(0).expand(B, -1, -1)
    qq = m.qproj(q).unsqueeze(1).expand(-1, N, -1)
    feat = torch.cat([h, xq, qq], -1)
    return {"h": h, "w": w, "node_logit": m.node_head(feat).squeeze(-1), "ans_logit": m.ans_head(feat).squeeze(-1)}


class EncodeThenMatch(nn.Module):
    def __init__(self, encoder="compgcn", d=64, layers=2, comp="mult", txt_dim=384, dropout=0.1):
        super().__init__()
        assert encoder in ("compgcn", "gcn", "mlp")
        self.encoder, self.d = encoder, d
        self.use_rel = encoder == "compgcn"
        self.node_in = nn.Linear(txt_dim, d)
        self.kind_emb = nn.Embedding(2, d)  # instance / class
        self.rel_in = nn.Linear(txt_dim, d)
        self.z_self = nn.Parameter(torch.randn(1, d) * 0.1 + 1.0)
        n_layers = 0 if encoder == "mlp" else layers
        self.layers = nn.ModuleList(CompGCNLayer(d, comp, self.use_rel, dropout) for _ in range(n_layers))
        _heads(self, d, txt_dim, dropout)

    def encode(self, g):
        """One pass per graph, independent of the question."""
        x = g["x"].float()
        h = self.node_in(x) + self.kind_emb(g["is_class"].long())
        z, z_self = self.rel_in(g["rel_x"].float()), self.z_self
        src, dst = g["edge_index"]
        rel = g["edge_type"]
        fwd = (rel % 2) == 0
        for layer in self.layers:
            h, z, z_self = layer(h, z, z_self, src, dst, rel, fwd)
        return h, (z if self.use_rel else torch.zeros_like(z))

    def forward(self, g, q):
        h, z = self.encode(g)
        B = q.size(0)
        return _read_out(self, h.unsqueeze(0).expand(B, -1, -1), z.unsqueeze(0).expand(B, -1, -1), g, q)

    edge_repr = ContextGNN.edge_repr


class CompGCNQC(nn.Module):
    """Question-conditioned CompGCN: ContextGNN's soft seeding and RelationGNN with CompGCN entity layers."""

    def __init__(self, d=64, layers=6, rel_layers=6, comp="mult", txt_dim=384, top_seeds=32, dropout=0.1):
        super().__init__()
        self.d, self.top_seeds = d, top_seeds
        self.rel = RelationGNN(d, rel_layers, layers, txt_dim, dropout)
        self.W0 = nn.Linear(txt_dim, d)  # seeding parameters, as in ContextGNN
        self.log_tau = nn.Parameter(torch.tensor(-2.3))
        self.bias = nn.Parameter(torch.tensor(-2.0))
        self.z_self = nn.Parameter(torch.randn(1, d) * 0.1 + 1.0)
        self.layers = nn.ModuleList(CompGCNLayer(d, comp, True, dropout) for _ in range(layers))
        _heads(self, d, txt_dim, dropout)

    seed = ContextGNN.seed  # top-32 soft seeds: sigmoid(cos(q, x) / tau + b) on the 32 most similar nodes
    edge_repr = ContextGNN.edge_repr

    def forward(self, g, q):
        a, cos = self.seed(q, g["x"].float())
        h = a.unsqueeze(-1) * self.W0(q).unsqueeze(1)  # [B, N, d]
        rels = self.rel(q, g["rel_x"].float(), g["rel_graph"], g["rel_graph_type"])  # one [B, R, d] per layer
        src, dst = g["edge_index"]
        rel = g["edge_type"]
        fwd = (rel % 2) == 0
        z_self = self.z_self
        for t, layer in enumerate(self.layers):
            h, _, z_self = layer(h, rels[t], z_self, src, dst, rel, fwd)
        return _read_out(self, h, rels[-1], g, q) | {"seed": a, "cos": cos}


def build(cfg):
    if cfg["encoder"] == "contextgnn":
        return ContextGNN(d=cfg["d"], rel_layers=cfg["rel_layers"], ent_layers=cfg["ent_layers"],
                          dropout=cfg["dropout"], deg_norm=cfg.get("deg_norm", False))
    if cfg["encoder"] == "compgcn_qc":
        return CompGCNQC(d=cfg["d"], layers=cfg["layers"], rel_layers=cfg["rel_layers"], comp=cfg["comp"],
                         dropout=cfg["dropout"])
    return EncodeThenMatch(encoder=cfg["encoder"], d=cfg["d"], layers=cfg["layers"], comp=cfg["comp"],
                           dropout=cfg["dropout"])


def load(path, dev):
    """A checkpoint written by train_baseline.py, or a retriever checkpoint (runs/checkpoints, artifacts/)."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    if ck["config"].get("encoder", "contextgnn") == "contextgnn":
        return load_model(path, dev)
    m = build(ck["config"]).to(dev)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck["config"]

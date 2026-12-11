"""NBFNet-QC: question-conditioned message passing over the building graph.

  seeding        soft seeds a(v) = sigmoid(cos(q, x_v) / tau + b), restricted to the top-32 nodes by cosine;
  relation GNN   question-conditioned relation embeddings from message passing over the relation graph
                 (relation types linked by shared entities), so unseen relation names get embeddings;
  entity GNN     h(v) <- LN(sum_{(u,r,v)} h(u) * w_r(q) + h0(v)) + h(v), with h0 = a(v) * W0 q;
                 optional source-degree normalisation (messages scaled by deg(u)^-1/2);
  heads          node relevance, answer nodes, edge relevance (edge_repr) and a path query vector.

All node states are batched over the questions of one building: h has shape [B, N, d].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


def mlp(i, h, o, p=0.1):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, o))


class ConditionalConv(MessagePassing):

    def __init__(self, d, dropout=0.1, deg_norm=False):
        super().__init__(aggr="add", node_dim=1)
        self.ln = nn.LayerNorm(d)
        self.lin = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.deg_norm = deg_norm

    def forward(self, h, h0, edge_index, edge_type, rel_emb):
        norm = None
        if self.deg_norm:
            deg = torch.bincount(edge_index[0], minlength=h.size(1)).clamp(min=1).float()
            norm = deg.pow(-0.5)[edge_index[0]]
        agg = self.propagate(edge_index, x=h, edge_type=edge_type, rel_emb=rel_emb, norm=norm)
        return self.drop(F.relu(self.ln(self.lin(agg) + h0))) + h

    def message(self, x_j, edge_type, rel_emb, norm):
        m = x_j * rel_emb[:, edge_type]
        return m if norm is None else m * norm.view(1, -1, 1)


class RelationGNN(nn.Module):

    def __init__(self, d, layers, n_entity_layers, txt_dim=384, dropout=0.1):
        super().__init__()
        self.rel_in = nn.Linear(txt_dim, d)
        self.q_in = nn.Linear(txt_dim, d)
        self.meta = nn.Parameter(torch.randn(layers, 4, d) * 0.1 + 1.0)
        self.convs = nn.ModuleList(ConditionalConv(d, dropout) for _ in range(layers))
        self.out = nn.ModuleList(nn.Linear(d, d) for _ in range(n_entity_layers))
        self.log_tau = nn.Parameter(torch.tensor(-2.3))

    def forward(self, q, rel_x, rel_graph, rel_graph_type):
        sim = torch.sigmoid((q @ rel_x.t()) / self.log_tau.exp() - 2.0)
        h0 = sim.unsqueeze(-1) * self.q_in(q).unsqueeze(1) + self.rel_in(rel_x).unsqueeze(0)
        h = h0
        if rel_graph.numel():
            for t, conv in enumerate(self.convs):
                h = conv(h, h0, rel_graph, rel_graph_type, self.meta[t].unsqueeze(0).expand(q.size(0), -1, -1))
        return [o(h) for o in self.out]


class ContextGNN(nn.Module):
    def __init__(self, d=64, rel_layers=6, ent_layers=6, txt_dim=384, top_seeds=32, dropout=0.1, deg_norm=False):
        super().__init__()
        self.d, self.top_seeds = d, top_seeds
        self.deg_norm = deg_norm
        self.rel = RelationGNN(d, rel_layers, ent_layers, txt_dim, dropout)
        self.W0 = nn.Linear(txt_dim, d)
        self.log_tau = nn.Parameter(torch.tensor(-2.3))
        self.bias = nn.Parameter(torch.tensor(-2.0))
        self.convs = nn.ModuleList(ConditionalConv(d, dropout, deg_norm) for _ in range(ent_layers))
        self.xproj = nn.Linear(txt_dim, d)
        self.qproj = nn.Linear(txt_dim, d)
        self.node_head = mlp(3 * d, 2 * d, 1, dropout)
        self.ans_head = mlp(3 * d, 2 * d, 1, dropout)
        self.edge_mlp = mlp(3 * d, 2 * d, d, dropout)
        self.edge_out = nn.Linear(d, 1)
        self.path_q = nn.Linear(txt_dim, d)

    def seed(self, q, x):
        cos = q @ x.t()
        a = torch.sigmoid(cos / self.log_tau.exp() + self.bias)
        k = min(self.top_seeds, x.size(0))
        top = cos.topk(k, dim=1).indices
        mask = torch.zeros_like(a).scatter_(1, top, 1.0)
        return a * mask, cos

    def forward(self, g, q):
        x = g["x"].float()
        B = q.size(0)
        a, cos = self.seed(q, x)
        h0 = a.unsqueeze(-1) * self.W0(q).unsqueeze(1)
        rels = self.rel(q, g["rel_x"].float(), g["rel_graph"], g["rel_graph_type"])
        h = h0
        for t, conv in enumerate(self.convs):
            h = conv(h, h0, g["edge_index"], g["edge_type"], rels[t])
        xq = self.xproj(x).unsqueeze(0).expand(B, -1, -1)
        qq = self.qproj(q).unsqueeze(1).expand(-1, x.size(0), -1)
        z = torch.cat([h, xq, qq], -1)
        return {"h": h, "w": rels[-1], "node_logit": self.node_head(z).squeeze(-1),
                "ans_logit": self.ans_head(z).squeeze(-1), "seed": a, "cos": cos}

    def edge_repr(self, out, b, eidx, g):
        """Edge representations and logits for question b and edge ids eidx."""
        s, t = g["edge_index"][0, eidx], g["edge_index"][1, eidx]
        r = g["edge_type"][eidx]
        h, w = out["h"][b], out["w"][b]
        rep = self.edge_mlp(torch.cat([h[s], w[r], h[t]], -1))
        return rep, self.edge_out(F.relu(rep)).squeeze(-1)


def load_model(ckpt, dev):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    c = ck["config"]
    m = ContextGNN(d=c["d"], rel_layers=c["rel_layers"], ent_layers=c["ent_layers"], dropout=c["dropout"],
                   deg_norm=c.get("deg_norm", False)).to(dev)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, c

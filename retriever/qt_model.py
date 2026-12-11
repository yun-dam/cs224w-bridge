
"""Query-template decoder: a schema-graph encoder conditioned on the question tokens, and an autoregressive
action decoder scored against the valid actions of each step (retriever.qt_graph).

  encoder   schema tokens (text vector + kind + log instance count); per layer: message passing along schema
            steps (both directions), self-attention, cross-attention to the question tokens, feed-forward;
  decoder   Transformer decoder over the action prefix (memory: schema tokens + question tokens); an action
            vector is [op, variable slot, variable class token, referenced token or step].
Question tokens: last hidden states of all-MiniLM-L6-v2 (at most 40 word pieces).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from retriever import qt_graph as Q

SC_KEYS = ["tok_x", "tok_kind", "tok_logn", "step_src", "step_pred", "step_dst", "step_inv", "step_logcnt"]
_ENC = None
_QCACHE = {}
MAX_QTOK = 40


def token_encoder():
    global _ENC
    if _ENC is None:
        from transformers import AutoModel, AutoTokenizer
        name = "sentence-transformers/all-MiniLM-L6-v2"
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _ENC = (AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(dev).eval(), dev)
    return _ENC


@torch.no_grad()
def question_tokens(texts, dev):
    miss = [t for t in dict.fromkeys(texts) if t not in _QCACHE]
    if miss:
        tok, mdl, edev = token_encoder()
        for i in range(0, len(miss), 64):
            chunk = miss[i:i + 64]
            enc = tok(chunk, padding=True, truncation=True, max_length=MAX_QTOK, return_tensors="pt").to(edev)
            out = mdl(**enc).last_hidden_state
            for j, t in enumerate(chunk):
                n = int(enc["attention_mask"][j].sum())
                _QCACHE[t] = out[j, :n].half().cpu()
    L = max(_QCACHE[t].size(0) for t in texts)
    qtok = torch.zeros(len(texts), L, 384)
    qmask = torch.ones(len(texts), L, dtype=torch.bool)
    for i, t in enumerate(texts):
        v = _QCACHE[t]
        qtok[i, : v.size(0)] = v.float()
        qmask[i, : v.size(0)] = False
    return qtok.to(dev), qmask.to(dev)


N_KIND = 6
MAX_VARS = 8
MAX_ACT = 24


def mlp(i, h, o, p=0.1):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, o))


class EncLayer(nn.Module):
    def __init__(self, d, heads, p):
        super().__init__()
        self.msg_in = nn.Linear(3 * d + 2, d)
        self.msg_out = nn.Linear(3 * d + 2, d)
        self.ln0 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))
        self.ln3 = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, h, steps, qtok, qmask):
        src, prd, dst, feat = steps
        B, T, d = h.shape
        fe = feat.unsqueeze(0).expand(B, -1, -1)
        m_in = self.msg_in(torch.cat([h[:, src], h[:, prd], h[:, dst], fe], -1))
        m_out = self.msg_out(torch.cat([h[:, dst], h[:, prd], h[:, src], fe], -1))
        agg = torch.zeros_like(h).index_add_(1, dst, m_in).index_add_(1, src, m_out)
        deg = torch.zeros(T, device=h.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float)) \
            .index_add_(0, src, torch.ones_like(src, dtype=torch.float)).clamp(min=1)
        h = self.ln0(h + self.drop(agg / deg.sqrt().view(1, T, 1)))
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.ln1(h + self.drop(a))
        c, _ = self.cross(h, qtok, qtok, key_padding_mask=qmask, need_weights=False)
        h = self.ln2(h + self.drop(c))
        return self.ln3(h + self.drop(self.ff(h)))


class QTModel(nn.Module):
    def __init__(self, d=128, layers=4, dec_layers=2, heads=4, txt_dim=384, dropout=0.1):
        super().__init__()
        self.d = d
        self.tok_in = nn.Linear(txt_dim, d)
        self.kind_emb = nn.Embedding(N_KIND, d)
        self.logn = nn.Linear(1, d)
        self.q_in = nn.Linear(txt_dim, d)
        self.q_pos = nn.Embedding(64, d)
        self.enc = nn.ModuleList(EncLayer(d, heads, dropout) for _ in range(layers))
        self.step_mlp = mlp(3 * d + 2, 2 * d, d, dropout)
        self.op_emb = nn.Embedding(len(Q.OPS), d)
        self.var_emb = nn.Embedding(MAX_VARS + 1, d)
        self.act_pos = nn.Embedding(MAX_ACT + 1, d)
        self.bos = nn.Parameter(torch.randn(d) * 0.02)
        self.act_in = nn.Linear(4 * d, d)
        dl = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout, activation="gelu", batch_first=True)
        self.dec = nn.TransformerDecoder(dl, dec_layers)
        self.score = mlp(5 * d, 2 * d, 1, dropout)
        self.none_ref = nn.Parameter(torch.zeros(d))

    def encode(self, sc_t, qtok, qmask):
        B = qtok.size(0)
        x = self.tok_in(sc_t["tok_x"].float()) + self.kind_emb(sc_t["tok_kind"]) + self.logn(sc_t["tok_logn"].unsqueeze(-1))
        h = x.unsqueeze(0).expand(B, -1, -1)
        q = self.q_in(qtok) + self.q_pos(torch.arange(qtok.size(1), device=qtok.device)).unsqueeze(0)
        feat = torch.stack([sc_t["step_inv"].float(), sc_t["step_logcnt"]], -1)
        steps = (sc_t["step_src"], sc_t["step_pred"], sc_t["step_dst"], feat)
        for layer in self.enc:
            h = layer(h, steps, q, qmask)
        src, prd, dst = steps[:3]
        e = self.step_mlp(torch.cat([h[:, src], h[:, prd], h[:, dst], feat.unsqueeze(0).expand(B, -1, -1)], -1))
        mem = torch.cat([h, q], 1)
        mem_mask = torch.cat([torch.zeros(B, h.size(1), dtype=torch.bool, device=h.device), qmask], 1)
        return h, e, mem, mem_mask

    def act_vectors(self, h_b, e_b, ops, vars_, refs, var_cls):
        d = self.d
        op = self.op_emb(ops)
        vslot = self.var_emb(torch.where(vars_ < 0, torch.full_like(vars_, MAX_VARS), vars_.clamp(max=MAX_VARS)))
        if var_cls:
            vc_tab = h_b[torch.tensor(var_cls, device=h_b.device)]
            vcls = torch.where((vars_ >= 0).unsqueeze(-1), vc_tab[vars_.clamp(min=0, max=len(var_cls) - 1)],
                               torch.zeros(len(ops), d, device=h_b.device))
        else:
            vcls = torch.zeros(len(ops), d, device=h_b.device)
        ref = torch.zeros(len(ops), d, device=h_b.device)
        is_anchor = ops == Q.ANCHOR
        has_step = (ops == Q.EXTEND) | (ops == Q.CONSTRAIN) | ((ops == Q.PROJECT) & (refs >= 0))
        if is_anchor.any():
            ref[is_anchor] = h_b[refs[is_anchor]]
        if has_step.any():
            ref[has_step] = e_b[refs[has_step]]
        ref = torch.where((is_anchor | has_step).unsqueeze(-1), ref, self.none_ref.expand(len(ops), d))
        return torch.cat([op, vslot, vcls, ref], -1)

    def decode_states(self, prefix_vecs, mem, mem_mask):
        B, L, _ = prefix_vecs.shape
        x = self.act_in(prefix_vecs)
        x = torch.cat([self.bos.view(1, 1, -1).expand(B, 1, -1), x], 1)
        x = x + self.act_pos(torch.arange(L + 1, device=x.device)).unsqueeze(0)
        mask = torch.triu(torch.ones(L + 1, L + 1, dtype=torch.bool, device=x.device), 1)
        return self.dec(x, mem, tgt_mask=mask, memory_key_padding_mask=mem_mask)

    def score_actions(self, state, cand_vecs):
        return self.score(torch.cat([state.unsqueeze(0).expand(cand_vecs.size(0), -1), cand_vecs], -1)).squeeze(-1)


def sample_loss(model, sc, h_b, e_b, mem_b, mask_b, actions, max_cands=4000):
    dev = h_b.device
    st = Q.State()
    pref, cand_sets = [], []
    for t, (op, v, ref) in enumerate(actions):
        cands = Q.valid_actions(sc, st)
        if (op, v, ref) not in cands:
            cands.append((op, v, ref))
        if len(cands) > max_cands:
            cands = cands[:max_cands] if (op, v, ref) in cands[:max_cands] else cands[:max_cands - 1] + [(op, v, ref)]
        cand_sets.append((cands, cands.index((op, v, ref)), list(st.var_cls)))
        ops = torch.tensor([op], device=dev); vs = torch.tensor([v], device=dev); rs = torch.tensor([ref], device=dev)
        pref.append(model.act_vectors(h_b, e_b, ops, vs, rs, list(st.var_cls))[0])
        st.apply(sc, op, v, ref)
    if not pref:
        return None
    prefix = torch.stack(pref).unsqueeze(0)
    states = model.decode_states(prefix, mem_b.unsqueeze(0), mask_b.unsqueeze(0))[0]
    loss, correct = 0.0, 0
    for t, (cands, gold, var_cls) in enumerate(cand_sets):
        ops = torch.tensor([c[0] for c in cands], device=dev)
        vs = torch.tensor([c[1] for c in cands], device=dev)
        rs = torch.tensor([c[2] for c in cands], device=dev)
        cv = model.act_vectors(h_b, e_b, ops, vs, rs, var_cls)
        lg = model.score_actions(states[t], cv)
        loss = loss + F.cross_entropy(lg.unsqueeze(0), torch.tensor([gold], device=dev))
        correct += int(lg.argmax().item() == gold)
    return loss / len(cand_sets), correct, len(cand_sets)


@torch.no_grad()
def beam_decode(model, sc, h_b, e_b, mem_b, mask_b, width=8, max_len=MAX_ACT, anchor_bias=None, n_out=16, len_alpha=0.0):
    dev = h_b.device
    beams = [(0.0, Q.State(), [], [])]
    finished = []
    for _ in range(max_len):
        new = []
        for lp, st, acts, pref in beams:
            cands = Q.valid_actions(sc, st)
            if not cands:
                continue
            prefix = torch.stack(pref).unsqueeze(0) if pref else torch.zeros(1, 0, 4 * model.d, device=dev)
            state = model.decode_states(prefix, mem_b.unsqueeze(0), mask_b.unsqueeze(0))[0, -1]
            ops = torch.tensor([c[0] for c in cands], device=dev)
            vs = torch.tensor([c[1] for c in cands], device=dev)
            rs = torch.tensor([c[2] for c in cands], device=dev)
            cv = model.act_vectors(h_b, e_b, ops, vs, rs, list(st.var_cls))
            lg = model.score_actions(state, cv)
            if anchor_bias and not st.var_cls:
                lg = lg + torch.tensor([anchor_bias.get(c[2], 0.0) for c in cands], device=dev)
            logp = F.log_softmax(lg, 0)
            k = min(width, len(cands))
            top = logp.topk(k)
            for val, i in zip(top.values.tolist(), top.indices.tolist()):
                a = cands[i]
                st2 = st.copy().apply(sc, *a)
                item = (lp + val, st2, acts + [a], pref + [cv[i]])
                (finished if st2.done else new).append(item)
        if not new:
            break
        new.sort(key=lambda x: -x[0])
        beams = new[:width]
        if len(finished) >= n_out and finished and beams and max(b[0] for b in beams) < min(f[0] for f in sorted(finished, key=lambda x: -x[0])[:n_out]):
            break
    finished.sort(key=lambda x: -(x[0] / ((1 + sum(1 for a in x[2] if a[0] == Q.EXTEND)) ** len_alpha)))
    out, seen = [], set()
    for lp, st, acts, _ in finished:
        sig = st.signature(sc)
        if sig in seen:
            continue
        seen.add(sig)
        out.append((lp, st, acts))
        if len(out) >= n_out:
            break
    return out


def load_qt(ckpt, dev):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    c = ck["config"]
    m = QTModel(c["d"], c["layers"], c["dec_layers"], c["heads"], dropout=0.0).to(dev)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, c

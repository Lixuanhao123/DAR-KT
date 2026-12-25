"""
DAR-KT: Dual-graph Adaptive Routing Knowledge Tracing with Behavior and Semantic Enhancement.

All model components are consolidated into this single file:
  - Graph layers: DenseGCNLayer, DenseGATLayer, BipartiteMessagePassingLayer
  - Behavior & temporal modules: BehaviorEncoder, TimeDecayModule, FusionGate
  - DAR-KT core modules:
      * DualPerspectiveGraphReasoner (DP-KGR)
      * AdaptiveBehaviorKnowledgeRouter (ABKR)
      * QuestionSemanticFusion (TextSem)
  - Full model: DARKT
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# Pre-item features (known BEFORE answering item t -> safe for predicting response[t])
PRE_BEHAVIOR_COLS: List[str] = [
    "time_since_prev_ms",
    "has_options",
]

# In-item process features (generated WHILE answering item t -> ONLY safe as history for step >= t+1)
HIST_BEHAVIOR_COLS: List[str] = [
    "visit_count",
    "dwell_ms",
    "first_dwell_ms",
    "n_events",
    "n_visit_events",
    "n_text_events",
    "n_input_events",
    "n_page_events",
    "n_answer_events",
    "n_submit_events",
    "n_tech_events",
    "n_confidence_events",
    "confidence_submitted",
    "answer_changes",
]


@dataclass
class DARKTConfig:
    """Configuration for DAR-KT model and training."""

    # Paths
    data_dir: str = "./data"
    seq_file: str = "train_valid_sequences_5fold_all.csv"
    behavior_file: str = "item_behavior_features.csv"
    output_dir: str = "./outputs"

    # Optional holdout split mode ("cv5" or "holdout")
    split_mode: str = "cv5"
    train_valid_file: str = "train_valid_sequences.csv"
    test_file: str = "test_sequences.csv"

    # Dataset dimensions
    num_q: int = 844
    num_c: int = 18
    maxlen: int = 200
    n_folds: int = 5

    # Architecture
    hidden_dim: int = 64
    emb_dim: int = 64
    gnn_type: str = "gcn"  # "gcn", "gat", or "bipartite"
    gnn_layers: int = 1
    gat_heads: int = 4
    dropout: float = 0.25
    edge_dropout: float = 0.1
    use_q_emb: bool = True

    # Graph construction (strictly computed on train fold only)
    graph_type: str = "hybrid"  # "transition", "cooccur", "hybrid", "qc_bipartite", "identity"
    trans_alpha: float = 0.7
    symmetrize_graph: bool = True

    # DAR-KT module switches
    use_behavior: bool = False
    use_time_decay: bool = True
    use_fusion_gate: bool = False
    beh_emb_dim: int = 16
    use_abkr: bool = True
    use_dp_kgr: bool = True
    use_routing_reg: bool = True
    routing_reg_weight: float = 0.05

    # Question text semantic enhancement
    use_text_sem: bool = True
    text_emb_file: str = "question_text_emb.npy"

    # Training
    epochs: int = 50
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    patience: int = 10
    seeds: List[int] = field(default_factory=lambda: [42, 43, 44])
    device: str = "auto"
    save_model: bool = True
    exp_name: str = "darkt"


# ==============================================================================
# Graph Neural Network Layers (Pure PyTorch)
# ==============================================================================


def apply_edge_dropout(adj: torch.Tensor, drop_rate: float, training: bool) -> torch.Tensor:
    """Randomly drop off-diagonal edges during training while preserving self-loops."""
    if not training or drop_rate <= 0.0:
        return adj
    eye = torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype)
    mask = (torch.rand_like(adj) >= drop_rate).to(adj.dtype)
    mask = torch.maximum(mask, eye)
    dropped = adj * mask
    row_sum = dropped.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    orig_sum = adj.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return dropped * (orig_sum / row_sum)


class DenseGCNLayer(nn.Module):
    """Residual Graph Convolutional layer for dense adjacency matrices."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2, edge_dropout: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.edge_dropout = edge_dropout
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        a = apply_edge_dropout(adj, self.edge_dropout, self.training)
        h = a @ self.lin(self.dropout(x))
        h = F.elu(h)
        return self.norm(self.res_proj(x) + self.dropout(h))


class DenseGATLayer(nn.Module):
    """Multi-head dense Graph Attention layer masked by adjacency support."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 4,
        dropout: float = 0.2,
        edge_dropout: float = 0.1,
    ):
        super().__init__()
        assert out_dim % heads == 0, f"out_dim ({out_dim}) must be divisible by heads ({heads})"
        self.heads = heads
        self.head_dim = out_dim // heads
        self.edge_dropout = edge_dropout

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))

        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        h = self.W(self.dropout(x)).view(N, self.heads, self.head_dim)
        e_src = (h * self.a_src).sum(dim=-1)
        e_dst = (h * self.a_dst).sum(dim=-1)
        scores = F.leaky_relu(e_src[:, None, :] + e_dst[None, :, :], negative_slope=0.2)

        a = apply_edge_dropout(adj, self.edge_dropout, self.training)
        edge_mask = (a > 0).unsqueeze(-1)
        scores = scores.masked_fill(~edge_mask, -1e9)
        attn = F.softmax(scores, dim=1)
        attn = self.dropout(attn)

        out = torch.einsum("ijh,jhd->ihd", attn, h).reshape(N, -1)
        out = F.elu(out)
        return self.norm(self.res_proj(x) + self.dropout(out))


class BipartiteMessagePassingLayer(nn.Module):
    """Lightweight residual message passing over the heterogeneous Q-C bipartite graph."""

    def __init__(self, dim: int, dropout: float = 0.2, edge_dropout: float = 0.1):
        super().__init__()
        self.gcn = DenseGCNLayer(dim, dim, dropout=dropout, edge_dropout=edge_dropout)

    def forward(
        self,
        q_emb: torch.Tensor,
        c_emb: torch.Tensor,
        qc_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_q = q_emb.size(0)
        x = torch.cat([q_emb, c_emb], dim=0)
        x_out = self.gcn(x, qc_adj)
        return x_out[:num_q], x_out[num_q:]


# ==============================================================================
# Core DAR-KT Modules
# ==============================================================================


class BehaviorEncoder(nn.Module):
    """Encodes normalized behavioral feature vectors into `out_dim`."""

    def __init__(self, in_dim: int, out_dim: int, enabled: bool = False, dropout: float = 0.2):
        super().__init__()
        self.enabled = enabled
        self.out_dim = out_dim
        if enabled:
            self.net = nn.Sequential(
                nn.Linear(in_dim, out_dim * 2),
                nn.LayerNorm(out_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(out_dim * 2, out_dim),
                nn.LayerNorm(out_dim),
            )
        else:
            self.net = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.net is None:
            return torch.zeros((*x.shape[:-1], self.out_dim), device=x.device, dtype=x.dtype)
        return self.net(x)


class TimeDecayModule(nn.Module):
    """
    Learnable sublinear log-time exponential forgetting gate:
        h_decayed = h * exp(-softplus(alpha) * log1p(dt_hours))
    """

    def __init__(self, hidden_dim: int, enabled: bool = False):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.alpha = nn.Parameter(torch.full((hidden_dim,), -2.0))
        else:
            self.alpha = None

    def forward(self, h: torch.Tensor, dt_hours: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.alpha is None:
            return h
        rate = F.softplus(self.alpha).unsqueeze(0)  # [1, H]
        delta = torch.log1p(dt_hours.clamp_min(0.0)).unsqueeze(-1)  # [B, 1]
        decay = torch.exp(-rate * delta)
        return h * decay


class FusionGate(nn.Module):
    """Gated residual fusion between main interaction state and auxiliary behavior."""

    def __init__(self, main_dim: int, aux_dim: int, enabled: bool = False, dropout: float = 0.2):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.aux_proj = nn.Linear(aux_dim, main_dim)
            self.gate = nn.Sequential(
                nn.Linear(main_dim + aux_dim, main_dim),
                nn.Sigmoid(),
            )
            self.norm = nn.LayerNorm(main_dim)
            self.dropout = nn.Dropout(dropout)
        else:
            self.aux_proj = None
            self.gate = None

    def forward(self, x_main: torch.Tensor, x_aux: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.aux_proj is None or self.gate is None:
            return x_main
        g = self.gate(torch.cat([x_main, x_aux], dim=-1))
        fused = x_main + g * self.dropout(self.aux_proj(x_aux))
        return self.norm(fused)


class AdaptiveBehaviorKnowledgeRouter(nn.Module):
    """
    Adaptive Behavior-Knowledge Routing (ABKR).

    Routes each historical interaction step (t-1) across three functional pathways:
      1. DENOISE      : filters noisy/redundant behavioral fluctuations on routine responses
      2. SELF-CAL     : self-calibrates the knowledge/performance representation
      3. CROSS-ENGAGE : cross-interacts shifted in-item behavior with knowledge embeddings

    Soft router weights: g = max(0, tanh(MLP([x_know; x_beh]))) in [0, 1).
    Optional consistency loss aligns routing distributions with knowledge similarity.
    """

    def __init__(self, know_dim: int, beh_dim: int, dropout: float = 0.2):
        super().__init__()
        self.denoise_path = nn.Sequential(
            nn.Linear(know_dim, know_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.self_cal_path = nn.Sequential(
            nn.Linear(know_dim, know_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(know_dim, know_dim),
        )
        self.cross_engage_path = nn.Sequential(
            nn.Linear(know_dim + beh_dim, know_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(know_dim, know_dim),
        )
        self.router = nn.Sequential(
            nn.Linear(know_dim + beh_dim, know_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(know_dim, 3),
        )
        self.norm = nn.LayerNorm(know_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x_know: torch.Tensor,
        x_beh: torch.Tensor,
        return_reg: bool = False,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        joint = torch.cat([x_know, x_beh], dim=-1)
        gates = F.relu(torch.tanh(self.router(joint)))  # [B, L, 3]

        p_denoise = self.denoise_path(x_know)
        p_self = self.self_cal_path(x_know)
        p_cross = self.cross_engage_path(joint)

        routed = (
            gates[..., 0:1] * p_denoise
            + gates[..., 1:2] * p_self
            + gates[..., 2:3] * p_cross
        )
        out = self.norm(x_know + self.dropout(routed))

        reg_loss = None
        if return_reg:
            if valid_mask is not None:
                w = valid_mask.unsqueeze(-1).to(x_know.dtype)
                denom = w.sum(dim=1).clamp_min(1.0)
                v_gate = (gates * w).sum(dim=1) / denom
                v_know = (x_know.detach() * w).sum(dim=1) / denom
            else:
                v_gate = gates.mean(dim=1)
                v_know = x_know.detach().mean(dim=1)

            if v_gate.size(0) >= 2:
                g_norm = F.normalize(v_gate, p=2, dim=-1, eps=1e-6)
                k_norm = F.normalize(v_know, p=2, dim=-1, eps=1e-6)
                reg_loss = F.mse_loss(g_norm @ g_norm.T, k_norm @ k_norm.T)
            else:
                reg_loss = x_know.new_tensor(0.0)

        return out, reg_loss


class DualPerspectiveGraphReasoner(nn.Module):
    """
    Dual-Perspective Knowledge Graph Reasoning (DP-KGR).

    Propagates KC embeddings over two train-fold-only KC graphs:
      1. Structural Curriculum Graph (co-occurrence cosine similarity)
      2. Sequential Mastery-Transition Graph (empirical practice transitions)
    and fuses them via a learned sigmoid gate:
      F_gate = sigmoid(W_g [H_struct; H_seq])
      H_out  = LN(X + W_h (F_gate * [H_struct; H_seq]))
    """

    def __init__(self, dim: int, dropout: float = 0.2, edge_dropout: float = 0.1):
        super().__init__()
        self.struct_lin = nn.Linear(dim, dim)
        self.seq_lin = nn.Linear(dim, dim)
        self.gate_lin = nn.Linear(dim * 2, dim * 2)
        self.fuse_proj = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.edge_dropout = edge_dropout

    def forward(self, x: torch.Tensor, struct_adj: torch.Tensor, seq_adj: torch.Tensor) -> torch.Tensor:
        a_s = apply_edge_dropout(struct_adj, self.edge_dropout, self.training)
        a_t = apply_edge_dropout(seq_adj, self.edge_dropout, self.training)

        h_s = F.elu(a_s @ self.struct_lin(self.dropout(x)))
        h_t = F.elu(a_t @ self.seq_lin(self.dropout(x)))

        concat_h = torch.cat([h_s, h_t], dim=-1)
        f_gate = torch.sigmoid(self.gate_lin(concat_h))
        fused = self.fuse_proj(f_gate * concat_h)
        return self.norm(x + self.dropout(fused))


class QuestionSemanticFusion(nn.Module):
    """
    Semantic-Enhanced Prediction Head fusion module.

    Projects frozen offline answer-free question text embeddings into `emb_dim`
    and fuses them with learned question embeddings via a gated residual block.
    """

    def __init__(self, text_dim: int, emb_dim: int, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(text_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(emb_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q_emb: torch.Tensor, q_text_raw: torch.Tensor) -> torch.Tensor:
        t_emb = self.proj(q_text_raw)
        g = self.gate(torch.cat([q_emb, t_emb], dim=-1))
        return self.norm(q_emb + g * self.dropout(t_emb))


# ==============================================================================
# Full DAR-KT Model
# ==============================================================================


class DARKT(nn.Module):
    """
    Dual-graph Adaptive Routing Knowledge Tracing (DAR-KT).

    Causal guarantee:
      To predict response at step t (t = 1..T-1), the model uses ONLY history 0..t-1
      (including shifted in-item behavior beh_hist[:, t-1]) and target identifiers /
      pre-item features / frozen answer-free text embeddings at step t.
    """

    def __init__(self, cfg: DARKTConfig, q_text_emb: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg
        self.num_q = cfg.num_q
        self.num_c = cfg.num_c
        self.emb_dim = cfg.emb_dim
        self.hidden_dim = cfg.hidden_dim
        self.gnn_type = cfg.gnn_type
        self.use_q_emb = cfg.use_q_emb

        # Base learnable embeddings
        self.c_emb = nn.Embedding(cfg.num_c, cfg.emb_dim)
        self.q_emb = nn.Embedding(cfg.num_q, cfg.emb_dim) if cfg.use_q_emb else None
        self.r_emb = nn.Embedding(2, cfg.emb_dim)

        nn.init.xavier_uniform_(self.c_emb.weight)
        if self.q_emb is not None:
            nn.init.xavier_uniform_(self.q_emb.weight)
        nn.init.xavier_uniform_(self.r_emb.weight)

        # 1. Graph encoder stack
        if cfg.gnn_type == "gcn":
            self.gnn_layers = nn.ModuleList(
                [
                    DenseGCNLayer(cfg.emb_dim, cfg.emb_dim, dropout=cfg.dropout, edge_dropout=cfg.edge_dropout)
                    for _ in range(cfg.gnn_layers)
                ]
            )
        elif cfg.gnn_type == "gat":
            self.gnn_layers = nn.ModuleList(
                [
                    DenseGATLayer(
                        cfg.emb_dim,
                        cfg.emb_dim,
                        heads=cfg.gat_heads,
                        dropout=cfg.dropout,
                        edge_dropout=cfg.edge_dropout,
                    )
                    for _ in range(cfg.gnn_layers)
                ]
            )
        elif cfg.gnn_type == "bipartite":
            self.gnn_layers = nn.ModuleList(
                [
                    BipartiteMessagePassingLayer(cfg.emb_dim, dropout=cfg.dropout, edge_dropout=cfg.edge_dropout)
                    for _ in range(cfg.gnn_layers)
                ]
            )
        else:
            raise ValueError(f"Unsupported gnn_type: {cfg.gnn_type}")

        # 2. Interaction encoder (past step t-1)
        inter_in_dim = cfg.emb_dim * (3 if cfg.use_q_emb else 2)
        self.inter_proj = nn.Sequential(
            nn.Linear(inter_in_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # 3. Behavior, routing, dual-graph, and forgetting modules
        self.use_beh_inputs = cfg.use_behavior or cfg.use_abkr
        self.hist_beh_encoder = BehaviorEncoder(
            in_dim=len(HIST_BEHAVIOR_COLS),
            out_dim=cfg.beh_emb_dim,
            enabled=self.use_beh_inputs,
            dropout=cfg.dropout,
        )
        self.pre_beh_encoder = BehaviorEncoder(
            in_dim=len(PRE_BEHAVIOR_COLS),
            out_dim=cfg.beh_emb_dim,
            enabled=self.use_beh_inputs,
            dropout=cfg.dropout,
        )
        self.abkr = (
            AdaptiveBehaviorKnowledgeRouter(
                know_dim=cfg.hidden_dim,
                beh_dim=cfg.beh_emb_dim,
                dropout=cfg.dropout,
            )
            if cfg.use_abkr
            else None
        )
        self.dp_kgr = (
            DualPerspectiveGraphReasoner(
                dim=cfg.emb_dim,
                dropout=cfg.dropout,
                edge_dropout=cfg.edge_dropout,
            )
            if cfg.use_dp_kgr
            else None
        )
        self.fusion_gate = FusionGate(
            main_dim=cfg.hidden_dim,
            aux_dim=cfg.beh_emb_dim,
            enabled=(cfg.use_behavior and cfg.use_fusion_gate and not cfg.use_abkr),
            dropout=cfg.dropout,
        )
        self.beh_add_proj = (
            nn.Linear(cfg.beh_emb_dim, cfg.hidden_dim)
            if (cfg.use_behavior and not cfg.use_fusion_gate and not cfg.use_abkr)
            else None
        )
        self.time_decay = TimeDecayModule(cfg.hidden_dim, enabled=cfg.use_time_decay)

        # 4. Knowledge state evolution
        self.gru_cell = nn.GRUCell(cfg.hidden_dim, cfg.hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)

        # 5. Optional frozen question text semantic fusion
        self.use_text_sem = bool(cfg.use_text_sem and q_text_emb is not None and cfg.use_q_emb)
        if self.use_text_sem:
            self.register_buffer("q_text_emb", q_text_emb.float())
            self.text_sem_fusion = QuestionSemanticFusion(
                text_dim=int(q_text_emb.size(1)),
                emb_dim=cfg.emb_dim,
                dropout=cfg.dropout,
            )
        else:
            self.q_text_emb = None
            self.text_sem_fusion = None

        # 6. Target-aware prediction head
        pred_in_dim = cfg.hidden_dim + cfg.emb_dim * (2 if cfg.use_q_emb else 1)
        if self.use_beh_inputs:
            pred_in_dim += cfg.beh_emb_dim
        self.pred_head = nn.Sequential(
            nn.Linear(pred_in_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def encode_graphs(self, graphs: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        c_h = self.c_emb.weight
        q_h = self.q_emb.weight if self.q_emb is not None else None

        if self.dp_kgr is not None:
            c_h = self.dp_kgr(c_h, graphs["kc_struct_adj"], graphs["kc_seq_adj"])

        if self.gnn_type == "bipartite":
            if q_h is None:
                raise ValueError("gnn_type='bipartite' requires use_q_emb=True")
            qc_adj = graphs["qc_adj"]
            for layer in self.gnn_layers:
                q_h, c_h = layer(q_h, c_h, qc_adj)
        else:
            if self.dp_kgr is None:
                kc_adj = graphs["kc_adj"]
                for layer in self.gnn_layers:
                    c_h = layer(c_h, kc_adj)

        return c_h, q_h

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        graphs: Dict[str, torch.Tensor],
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        q = batch["q"]  # [B, T]
        c = batch["c"]  # [B, T]
        r = batch["r"]  # [B, T]
        mask = batch["mask"]  # [B, T]
        beh_pre = batch["beh_pre"]  # [B, T, pre_dim]
        beh_hist = batch["beh_hist"]  # [B, T, hist_dim]
        dt_hours = batch["dt_hours"]  # [B, T]

        B, T = q.shape
        c_table, q_table = self.encode_graphs(graphs)

        # Past steps: 0 .. T-2
        c_past = c_table[c[:, :-1]]
        r_past = self.r_emb(r[:, :-1])
        if q_table is not None:
            q_past = q_table[q[:, :-1]]
            inter_raw = torch.cat([c_past, q_past, r_past], dim=-1)
        else:
            inter_raw = torch.cat([c_past, r_past], dim=-1)

        inter_emb = self.inter_proj(inter_raw)
        aux_loss = None

        # Shifted historical behavior injection (strictly past step t-1)
        if self.use_beh_inputs:
            b_hist_emb = self.hist_beh_encoder(beh_hist[:, :-1])
            if self.abkr is not None:
                inter_emb, aux_loss = self.abkr(
                    inter_emb,
                    b_hist_emb,
                    return_reg=self.cfg.use_routing_reg and self.training,
                    valid_mask=mask[:, :-1],
                )
            elif self.cfg.use_fusion_gate:
                inter_emb = self.fusion_gate(inter_emb, b_hist_emb)
            else:
                inter_emb = inter_emb + self.dropout(self.beh_add_proj(b_hist_emb))

        # Two-stage log-time exponential forgetting with GRU state evolution
        h = torch.zeros((B, self.hidden_dim), device=q.device, dtype=inter_emb.dtype)
        h_seq = []
        for t in range(T - 1):
            h = self.time_decay(h, dt_hours[:, t])
            h = self.gru_cell(inter_emb[:, t], h)
            h_pred = self.time_decay(h, dt_hours[:, t + 1])
            h_seq.append(h_pred)
        h_states = torch.stack(h_seq, dim=1)

        # Target steps: 1 .. T-1
        c_tgt = c_table[c[:, 1:]]
        pred_parts = [h_states, c_tgt]
        if q_table is not None:
            q_tgt = q_table[q[:, 1:]]
            if self.text_sem_fusion is not None and self.q_text_emb is not None:
                q_tgt = self.text_sem_fusion(q_tgt, self.q_text_emb[q[:, 1:]])
            pred_parts.append(q_tgt)
        if self.use_beh_inputs:
            pred_parts.append(self.pre_beh_encoder(beh_pre[:, 1:]))

        logits = self.pred_head(torch.cat(pred_parts, dim=-1)).squeeze(-1)
        if return_aux:
            return logits, aux_loss
        return logits

"""
Data loading, leak-free per-fold behavior scaling, and train-fold-only graph construction
for DAR-KT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from darkt import HIST_BEHAVIOR_COLS, PRE_BEHAVIOR_COLS


LOG1P_COLS: List[str] = [
    "time_since_prev_ms",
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
    "answer_changes",
]


# ==============================================================================
# Dataset & Leak-Free Behavior Scaling
# ==============================================================================


def _parse_seq(val: object, maxlen: int) -> List[int]:
    arr = [int(x) for x in str(val).split(",")]
    if len(arr) > maxlen:
        return arr[:maxlen]
    if len(arr) < maxlen:
        arr.extend([-1] * (maxlen - len(arr)))
    return arr


def load_sequence_df(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["fold"] = df["fold"].astype(int)
    df["uid"] = df["uid"].astype(int)
    return df


def load_behavior_df(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["uid"] = df["uid"].astype(int)
    df["step_idx"] = df["step_idx"].astype(int)
    return df


class FoldBehaviorScaler:
    """Median imputation + optional log1p + z-score standardization fit strictly on train fold."""

    def __init__(self, cols: List[str], log1p_cols: Optional[List[str]] = None):
        self.cols = cols
        self.log1p_set = set(log1p_cols or [])
        self.medians: Dict[str, float] = {}
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}

    def fit(self, df_train: pd.DataFrame) -> "FoldBehaviorScaler":
        for col in self.cols:
            s = pd.to_numeric(df_train[col], errors="coerce")
            med = float(s.median()) if s.notna().any() else 0.0
            self.medians[col] = med
            arr = s.fillna(med).to_numpy(dtype=np.float64)
            if col in self.log1p_set:
                arr = np.log1p(np.maximum(arr, 0.0))
            mean = float(arr.mean())
            std = float(arr.std())
            self.means[col] = mean
            self.stds[col] = std if std > 1e-8 else 1.0
        return self

    def transform_to_map(self, df: pd.DataFrame) -> Dict[int, np.ndarray]:
        mat = np.zeros((len(df), len(self.cols)), dtype=np.float32)
        for j, col in enumerate(self.cols):
            s = pd.to_numeric(df[col], errors="coerce").fillna(self.medians[col])
            arr = s.to_numpy(dtype=np.float64)
            if col in self.log1p_set:
                arr = np.log1p(np.maximum(arr, 0.0))
            arr = (arr - self.means[col]) / self.stds[col]
            mat[:, j] = arr.astype(np.float32)

        df_tmp = pd.DataFrame({"uid": df["uid"].values, "step_idx": df["step_idx"].values})
        out: Dict[int, np.ndarray] = {}
        for uid, g in df_tmp.groupby("uid", sort=False):
            idx = g.sort_values("step_idx").index.to_numpy()
            out[int(uid)] = mat[idx]
        return out


def prepare_behavior_maps(
    beh_df: pd.DataFrame,
    train_uids: set[int],
    eval_uids: set[int],
    pre_cols: List[str] = PRE_BEHAVIOR_COLS,
    hist_cols: List[str] = HIST_BEHAVIOR_COLS,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Fit scalers strictly on `train_uids` and transform `train_uids | eval_uids`."""
    df_tr = beh_df[beh_df["uid"].isin(train_uids)].copy()
    df_all = beh_df[beh_df["uid"].isin(train_uids | eval_uids)].copy()

    pre_scaler = FoldBehaviorScaler(pre_cols, LOG1P_COLS).fit(df_tr)
    hist_scaler = FoldBehaviorScaler(hist_cols, LOG1P_COLS).fit(df_tr)

    pre_map = pre_scaler.transform_to_map(df_all)
    hist_map = hist_scaler.transform_to_map(df_all)

    dt_map: Dict[int, np.ndarray] = {}
    for uid, g in df_all.groupby("uid", sort=False):
        g = g.sort_values("step_idx")
        dt_ms = pd.to_numeric(g["time_since_prev_ms"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        dt_hours = np.maximum(dt_ms, 0.0) / (1000.0 * 3600.0)
        dt_map[int(uid)] = dt_hours

    return pre_map, hist_map, dt_map


class KTDataset(Dataset):
    """Per-student padded KT sequence dataset."""

    def __init__(
        self,
        seq_df: pd.DataFrame,
        maxlen: int = 200,
        pre_map: Optional[Dict[int, np.ndarray]] = None,
        hist_map: Optional[Dict[int, np.ndarray]] = None,
        dt_map: Optional[Dict[int, np.ndarray]] = None,
        pre_dim: int = len(PRE_BEHAVIOR_COLS),
        hist_dim: int = len(HIST_BEHAVIOR_COLS),
    ):
        super().__init__()
        self.samples: List[Dict[str, torch.Tensor]] = []

        for _, row in seq_df.iterrows():
            uid = int(row["uid"])
            q_raw = _parse_seq(row["questions"], maxlen)
            c_raw = _parse_seq(row["concepts"], maxlen)
            r_raw = _parse_seq(row["responses"], maxlen)
            sm_raw = _parse_seq(row["selectmasks"], maxlen)

            mask = [1.0 if s == 1 else 0.0 for s in sm_raw]
            L = int(sum(mask))
            q = [x if x >= 0 else 0 for x in q_raw]
            c = [x if x >= 0 else 0 for x in c_raw]
            r = [x if x >= 0 else 0 for x in r_raw]

            beh_pre = torch.zeros((maxlen, pre_dim), dtype=torch.float32)
            beh_hist = torch.zeros((maxlen, hist_dim), dtype=torch.float32)
            dt_hours = torch.zeros((maxlen,), dtype=torch.float32)

            if pre_map is not None and uid in pre_map:
                arr = pre_map[uid][:L]
                beh_pre[: len(arr)] = torch.tensor(arr.tolist(), dtype=torch.float32)
            if hist_map is not None and uid in hist_map:
                arr = hist_map[uid][:L]
                beh_hist[: len(arr)] = torch.tensor(arr.tolist(), dtype=torch.float32)
            if dt_map is not None and uid in dt_map:
                arr = dt_map[uid][:L]
                dt_hours[: len(arr)] = torch.tensor(arr.tolist(), dtype=torch.float32)

            self.samples.append(
                {
                    "uid": torch.tensor(uid, dtype=torch.long),
                    "q": torch.tensor(q, dtype=torch.long),
                    "c": torch.tensor(c, dtype=torch.long),
                    "r": torch.tensor(r, dtype=torch.long),
                    "mask": torch.tensor(mask, dtype=torch.float32),
                    "beh_pre": beh_pre,
                    "beh_hist": beh_hist,
                    "dt_hours": dt_hours,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


# ==============================================================================
# Train-Fold-Only Knowledge Graph Construction
# ==============================================================================


def _extract_valid_concepts(seq_df: pd.DataFrame) -> list[list[int]]:
    seqs = []
    for _, row in seq_df.iterrows():
        cs = [int(x) for x in str(row["concepts"]).split(",")]
        sm = [int(x) for x in str(row["selectmasks"]).split(",")]
        seqs.append([c for c, s in zip(cs, sm) if s == 1 and c >= 0])
    return seqs


def _extract_valid_qc(seq_df: pd.DataFrame) -> list[tuple[int, int]]:
    pairs = []
    for _, row in seq_df.iterrows():
        qs = [int(x) for x in str(row["questions"]).split(",")]
        cs = [int(x) for x in str(row["concepts"]).split(",")]
        sm = [int(x) for x in str(row["selectmasks"]).split(",")]
        for q, c, s in zip(qs, cs, sm):
            if s == 1 and q >= 0 and c >= 0:
                pairs.append((q, c))
    return pairs


def _normalize_adj(adj: np.ndarray, symmetric: bool = True, add_self_loop: bool = True) -> np.ndarray:
    A = adj.astype(np.float32).copy()
    if symmetric:
        A = 0.5 * (A + A.T)
    if add_self_loop:
        np.fill_diagonal(A, A.diagonal() + 1.0)
    deg = A.sum(axis=1)
    if symmetric:
        deg_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
        return (deg_inv_sqrt[:, None] * A * deg_inv_sqrt[None, :]).astype(np.float32)
    deg_inv = np.where(deg > 0, 1.0 / deg, 0.0)
    return (deg_inv[:, None] * A).astype(np.float32)


def build_kc_transition_adj(train_df: pd.DataFrame, num_c: int, symmetrize: bool = True) -> np.ndarray:
    """Build directed/symmetrized KC-to-KC transition graph from train fold ONLY."""
    counts = np.zeros((num_c, num_c), dtype=np.float32)
    for seq in _extract_valid_concepts(train_df):
        for i in range(len(seq) - 1):
            src, dst = seq[i], seq[i + 1]
            if src != dst:
                counts[src, dst] += 1.0
    row_sums = counts.sum(axis=1, keepdims=True)
    probs = np.divide(counts, np.where(row_sums > 0, row_sums, 1.0))
    return _normalize_adj(probs, symmetric=symmetrize, add_self_loop=True)


def build_kc_cooccur_adj(train_df: pd.DataFrame, num_c: int) -> np.ndarray:
    """Build student-level KC co-occurrence cosine similarity graph from train fold ONLY."""
    seqs = _extract_valid_concepts(train_df)
    mat = np.zeros((len(seqs), num_c), dtype=np.float32)
    for i, seq in enumerate(seqs):
        for c in seq:
            mat[i, c] += 1.0
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    mat_norm = np.divide(mat, np.where(norms > 0, norms, 1.0))
    sim = mat_norm.T @ mat_norm
    np.fill_diagonal(sim, 0.0)
    return _normalize_adj(sim, symmetric=True, add_self_loop=True)


def build_qc_bipartite_adj(train_df: pd.DataFrame, num_q: int, num_c: int) -> np.ndarray:
    """Build normalized heterogeneous Q-C bipartite adjacency from train fold ONLY."""
    N = num_q + num_c
    adj = np.zeros((N, N), dtype=np.float32)
    for q, c in set(_extract_valid_qc(train_df)):
        adj[q, num_q + c] = 1.0
        adj[num_q + c, q] = 1.0
    return _normalize_adj(adj, symmetric=True, add_self_loop=True)


def build_fold_graphs(
    train_df: pd.DataFrame,
    num_q: int,
    num_c: int,
    graph_type: str = "hybrid",
    trans_alpha: float = 0.7,
    symmetrize: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, torch.Tensor]:
    """Return PyTorch graph tensors built STRICTLY on `train_df`."""
    a_tr = build_kc_transition_adj(train_df, num_c, symmetrize=symmetrize)
    a_co = build_kc_cooccur_adj(train_df, num_c)
    t_tr = torch.tensor(a_tr.tolist(), dtype=torch.float32, device=device)
    t_co = torch.tensor(a_co.tolist(), dtype=torch.float32, device=device)

    if graph_type == "identity":
        kc_adj = np.eye(num_c, dtype=np.float32)
        return {
            "kc_adj": torch.tensor(kc_adj.tolist(), dtype=torch.float32, device=device),
            "kc_struct_adj": t_co,
            "kc_seq_adj": t_tr,
        }
    if graph_type == "transition":
        return {"kc_adj": t_tr, "kc_struct_adj": t_co, "kc_seq_adj": t_tr}
    if graph_type == "cooccur":
        return {"kc_adj": t_co, "kc_struct_adj": t_co, "kc_seq_adj": t_tr}
    if graph_type == "hybrid":
        kc_adj = trans_alpha * a_tr + (1.0 - trans_alpha) * a_co
        return {
            "kc_adj": torch.tensor(kc_adj.tolist(), dtype=torch.float32, device=device),
            "kc_struct_adj": t_co,
            "kc_seq_adj": t_tr,
        }
    if graph_type == "qc_bipartite":
        qc_adj = build_qc_bipartite_adj(train_df, num_q, num_c)
        return {
            "kc_adj": t_tr,
            "kc_struct_adj": t_co,
            "kc_seq_adj": t_tr,
            "qc_adj": torch.tensor(qc_adj.tolist(), dtype=torch.float32, device=device),
        }

    raise ValueError(f"Unsupported graph_type: {graph_type}")

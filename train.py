"""
Training, 5-fold cross-validation, multi-seed aggregation, and OOF evaluation for DAR-KT.

Example:
    python train.py --data_dir /path/to/pykt_college_english --exp_name darkt
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader, Sampler

from darkt import DARKT, DARKTConfig
from data_utils import (
    KTDataset,
    build_fold_graphs,
    load_behavior_df,
    load_sequence_df,
    prepare_behavior_maps,
)


# ==============================================================================
# Reproducibility, Logging & Metrics
# ==============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def setup_logger(log_path: str | None = None, name: str = "darkt") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_path is not None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute AUC, ACC, RMSE, Macro-F1, and minority Wrong-F1."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(np.int64)

    auc = float("nan") if len(np.unique(y_true)) < 2 else float(roc_auc_score(y_true, y_prob))
    acc = float(accuracy_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_prob)))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    wrong_f1 = float(f1_score(1 - y_true, 1 - y_pred, pos_label=1, zero_division=0))

    return {
        "auc": auc,
        "acc": acc,
        "rmse": rmse,
        "macro_f1": macro_f1,
        "wrong_f1": wrong_f1,
    }


class PureRandomSampler(Sampler[int]):
    """RandomSampler avoiding .numpy() for PyTorch 2.1 + NumPy 2.x compatibility."""

    def __init__(self, n: int):
        self.n = n

    def __iter__(self):
        return iter(torch.randperm(self.n).tolist())

    def __len__(self) -> int:
        return self.n


# ==============================================================================
# Training & Evaluation Loops
# ==============================================================================


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def train_one_epoch(
    model: DARKT,
    loader: DataLoader,
    graphs: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
    routing_reg_weight: float = 0.0,
) -> float:
    model.train()
    total_loss = 0.0
    total_cnt = 0

    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        optimizer.zero_grad()

        logits, aux_loss = model(batch, graphs, return_aux=True)
        targets = batch["r"][:, 1:].float()
        mask = batch["mask"][:, 1:] > 0.5

        if mask.sum().item() == 0:
            continue

        loss = criterion(logits[mask], targets[mask])
        if aux_loss is not None and routing_reg_weight > 0:
            loss = loss + routing_reg_weight * aux_loss
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        n = int(mask.sum().item())
        total_loss += float(loss.item()) * n
        total_cnt += n

    return total_loss / max(total_cnt, 1)


@torch.no_grad()
def evaluate(
    model: DARKT,
    loader: DataLoader,
    graphs: Dict[str, torch.Tensor],
    device: torch.device,
    fold: int,
    seed: int,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    model.eval()
    rows_uid: List[int] = []
    rows_step: List[int] = []
    rows_q: List[int] = []
    rows_c: List[int] = []
    rows_y: List[int] = []
    rows_p: List[float] = []

    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        logits = model(batch, graphs)
        probs = torch.sigmoid(logits)

        uids = batch["uid"].detach().cpu().tolist()
        qs = batch["q"][:, 1:].detach().cpu().tolist()
        cs = batch["c"][:, 1:].detach().cpu().tolist()
        ys = batch["r"][:, 1:].detach().cpu().tolist()
        ms = (batch["mask"][:, 1:] > 0.5).detach().cpu().tolist()
        ps = probs.detach().cpu().tolist()

        for b_idx, uid in enumerate(uids):
            for t_idx, valid in enumerate(ms[b_idx]):
                if valid:
                    rows_uid.append(int(uid))
                    rows_step.append(int(t_idx + 1))
                    rows_q.append(int(qs[b_idx][t_idx]))
                    rows_c.append(int(cs[b_idx][t_idx]))
                    rows_y.append(int(ys[b_idx][t_idx]))
                    rows_p.append(float(ps[b_idx][t_idx]))

    metrics = compute_metrics(np.asarray(rows_y), np.asarray(rows_p))
    pred_df = pd.DataFrame(
        {
            "uid": rows_uid,
            "step_idx": rows_step,
            "qid": rows_q,
            "cid": rows_c,
            "y_true": rows_y,
            "y_pred": rows_p,
            "fold": fold,
            "seed": seed,
        }
    )
    return metrics, pred_df


def run_fold(
    cfg: DARKTConfig,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    beh_df: pd.DataFrame | None,
    q_text_emb: torch.Tensor | None,
    fold: int,
    seed: int,
    device: torch.device,
    out_dir: Path,
    logger: logging.Logger,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    set_seed(seed * 100 + max(fold, 0))

    graphs = build_fold_graphs(
        train_df=train_df,
        num_q=cfg.num_q,
        num_c=cfg.num_c,
        graph_type=cfg.graph_type,
        trans_alpha=cfg.trans_alpha,
        symmetrize=cfg.symmetrize_graph,
        device=device,
    )

    pre_map = hist_map = dt_map = None
    if beh_df is not None and (cfg.use_behavior or cfg.use_abkr or cfg.use_time_decay):
        train_uids = set(int(u) for u in train_df["uid"].tolist())
        eval_uids = set(int(u) for u in eval_df["uid"].tolist())
        pre_map, hist_map, dt_map = prepare_behavior_maps(beh_df, train_uids, eval_uids)

    ds_train = KTDataset(train_df, cfg.maxlen, pre_map, hist_map, dt_map)
    ds_eval = KTDataset(eval_df, cfg.maxlen, pre_map, hist_map, dt_map)

    dl_train = DataLoader(ds_train, batch_size=cfg.batch_size, sampler=PureRandomSampler(len(ds_train)), drop_last=False)
    dl_eval = DataLoader(ds_eval, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    model = DARKT(cfg, q_text_emb=q_text_emb).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_epoch = 0
    best_metrics: Dict[str, float] = {}
    best_pred_df = pd.DataFrame()
    best_state = None
    bad_epochs = 0

    for epoch in range(1, cfg.epochs + 1):
        tr_loss = train_one_epoch(
            model,
            dl_train,
            graphs,
            optimizer,
            criterion,
            device,
            cfg.grad_clip,
            routing_reg_weight=cfg.routing_reg_weight if cfg.use_routing_reg else 0.0,
        )
        ev_metrics, ev_pred_df = evaluate(model, dl_eval, graphs, device, fold=fold, seed=seed)

        score = ev_metrics["auc"]
        if np.isnan(score):
            score = -ev_metrics["rmse"]

        if score > best_auc:
            best_auc = score
            best_epoch = epoch
            best_metrics = ev_metrics
            best_pred_df = ev_pred_df
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch == 1 or epoch % 10 == 0 or bad_epochs == cfg.patience:
            logger.info(
                f"  [seed={seed} fold={fold} ep={epoch:02d}] loss={tr_loss:.4f} "
                f"auc={ev_metrics['auc']:.4f} acc={ev_metrics['acc']:.4f} "
                f"rmse={ev_metrics['rmse']:.4f} macro_f1={ev_metrics['macro_f1']:.4f} "
                f"wrong_f1={ev_metrics['wrong_f1']:.4f}"
            )

        if bad_epochs >= cfg.patience:
            logger.info(f"  Early stop at epoch {epoch} (best epoch={best_epoch}, best auc={best_metrics['auc']:.4f})")
            break

    if cfg.save_model and best_state is not None:
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt_dir / f"best_seed{seed}_fold{fold}.pt")

    best_metrics = dict(best_metrics)
    best_metrics["best_epoch"] = best_epoch
    best_metrics["fold"] = fold
    best_metrics["seed"] = seed
    return best_metrics, best_pred_df


def parse_args() -> DARKTConfig:
    d = DARKTConfig()
    p = argparse.ArgumentParser(description="DAR-KT Training & 5-Fold Cross-Validation")
    p.add_argument("--data_dir", type=str, default=d.data_dir)
    p.add_argument("--seq_file", type=str, default=d.seq_file)
    p.add_argument("--behavior_file", type=str, default=d.behavior_file)
    p.add_argument("--output_dir", type=str, default=d.output_dir)
    p.add_argument("--exp_name", type=str, default=d.exp_name)

    p.add_argument("--split_mode", type=str, default=d.split_mode, choices=["cv5", "holdout"])
    p.add_argument("--num_q", type=int, default=d.num_q)
    p.add_argument("--num_c", type=int, default=d.num_c)
    p.add_argument("--maxlen", type=int, default=d.maxlen)
    p.add_argument("--n_folds", type=int, default=d.n_folds)

    p.add_argument("--gnn_type", type=str, default=d.gnn_type, choices=["gcn", "gat", "bipartite"])
    p.add_argument("--graph_type", type=str, default=d.graph_type, choices=["transition", "cooccur", "hybrid", "qc_bipartite", "identity"])
    p.add_argument("--gnn_layers", type=int, default=d.gnn_layers)
    p.add_argument("--gat_heads", type=int, default=d.gat_heads)
    p.add_argument("--hidden_dim", type=int, default=d.hidden_dim)
    p.add_argument("--emb_dim", type=int, default=d.emb_dim)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--edge_dropout", type=float, default=d.edge_dropout)
    p.add_argument("--no_q_emb", action="store_true")

    # Module switches (enabled by default for full DAR-KT)
    p.add_argument("--use_behavior", action="store_true")
    p.add_argument("--beh_emb_dim", type=int, default=d.beh_emb_dim)
    p.add_argument("--no_abkr", action="store_true")
    p.add_argument("--no_dp_kgr", action="store_true")
    p.add_argument("--no_routing_reg", action="store_true")
    p.add_argument("--routing_reg_weight", type=float, default=d.routing_reg_weight)
    p.add_argument("--no_time_decay", action="store_true")
    p.add_argument("--no_text_sem", action="store_true")
    p.add_argument("--text_emb_file", type=str, default=d.text_emb_file)

    # Training
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch_size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight_decay", type=float, default=d.weight_decay)
    p.add_argument("--grad_clip", type=float, default=d.grad_clip)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--seeds", type=int, nargs="+", default=d.seeds)
    p.add_argument("--device", type=str, default=d.device)
    p.add_argument("--no_save_model", action="store_true")

    args = p.parse_args()
    return DARKTConfig(
        data_dir=args.data_dir,
        seq_file=args.seq_file,
        behavior_file=args.behavior_file,
        output_dir=args.output_dir,
        exp_name=args.exp_name,
        split_mode=args.split_mode,
        num_q=args.num_q,
        num_c=args.num_c,
        maxlen=args.maxlen,
        n_folds=args.n_folds,
        gnn_type=args.gnn_type,
        graph_type=args.graph_type,
        gnn_layers=args.gnn_layers,
        gat_heads=args.gat_heads,
        hidden_dim=args.hidden_dim,
        emb_dim=args.emb_dim,
        dropout=args.dropout,
        edge_dropout=args.edge_dropout,
        use_q_emb=not args.no_q_emb,
        use_behavior=args.use_behavior,
        beh_emb_dim=args.beh_emb_dim,
        use_abkr=not args.no_abkr,
        use_dp_kgr=not args.no_dp_kgr,
        use_routing_reg=not args.no_routing_reg,
        routing_reg_weight=args.routing_reg_weight,
        use_time_decay=not args.no_time_decay,
        use_text_sem=not args.no_text_sem,
        text_emb_file=args.text_emb_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        patience=args.patience,
        seeds=args.seeds,
        device=args.device,
        save_model=not args.no_save_model,
    )


def main() -> None:
    cfg = parse_args()
    out_dir = Path(cfg.output_dir) / cfg.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(str(out_dir / "train.log"))
    device = get_device(cfg.device)

    logger.info(f"Experiment: {cfg.exp_name} | gnn={cfg.gnn_type} | graph={cfg.graph_type}")
    logger.info(
        f"Modules: dp_kgr={cfg.use_dp_kgr}, abkr={cfg.use_abkr}, "
        f"routing_reg={cfg.use_routing_reg}, time_decay={cfg.use_time_decay}, text_sem={cfg.use_text_sem}"
    )
    logger.info(f"Device: {device} | split_mode={cfg.split_mode} | seeds={cfg.seeds}")

    beh_df = None
    beh_path = Path(cfg.data_dir) / cfg.behavior_file
    if (cfg.use_behavior or cfg.use_abkr or cfg.use_time_decay) and beh_path.exists():
        beh_df = load_behavior_df(beh_path)
        logger.info(f"Loaded behavior features: {beh_df.shape}")

    q_text_emb = None
    if cfg.use_text_sem:
        emb_path = Path(cfg.data_dir) / cfg.text_emb_file
        if not emb_path.exists():
            raise FileNotFoundError(f"Text embedding file not found: {emb_path}")
        emb_np = np.load(emb_path)
        q_text_emb = torch.tensor(emb_np.tolist(), dtype=torch.float32)
        logger.info(f"Loaded question text embeddings: {tuple(q_text_emb.shape)} from {cfg.text_emb_file}")

    all_fold_rows: List[Dict[str, float]] = []
    all_oof_dfs: List[pd.DataFrame] = []

    if cfg.split_mode == "cv5":
        seq_df = load_sequence_df(Path(cfg.data_dir) / cfg.seq_file)
        logger.info(f"Loaded {len(seq_df)} students from {cfg.seq_file}")

        for seed in cfg.seeds:
            for fold in range(cfg.n_folds):
                logger.info(f"--- Seed {seed} | Fold {fold}/{cfg.n_folds - 1} ---")
                tr_df = seq_df[seq_df["fold"] != fold].reset_index(drop=True)
                va_df = seq_df[seq_df["fold"] == fold].reset_index(drop=True)
                metrics, pred_df = run_fold(cfg, tr_df, va_df, beh_df, q_text_emb, fold, seed, device, out_dir, logger)
                all_fold_rows.append(metrics)
                all_oof_dfs.append(pred_df)
    else:
        tv_df = load_sequence_df(Path(cfg.data_dir) / cfg.train_valid_file)
        te_df = load_sequence_df(Path(cfg.data_dir) / cfg.test_file)
        logger.info(f"Holdout mode: train_valid={len(tv_df)} students, test={len(te_df)} students")
        for seed in cfg.seeds:
            metrics, pred_df = run_fold(cfg, tv_df, te_df, beh_df, q_text_emb, fold=-1, seed=seed, device=device, out_dir=out_dir, logger=logger)
            all_fold_rows.append(metrics)
            all_oof_dfs.append(pred_df)

    df_metrics = pd.DataFrame(all_fold_rows)
    df_oof = pd.concat(all_oof_dfs, ignore_index=True)
    df_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    df_oof.to_csv(out_dir / "oof_predictions.csv", index=False)

    metric_cols = ["auc", "acc", "rmse", "macro_f1", "wrong_f1"]
    summary = {
        "exp_name": cfg.exp_name,
        "config": cfg.__dict__,
        "mean_std_across_runs": {
            m: {"mean": round(float(df_metrics[m].mean()), 6), "std": round(float(df_metrics[m].std(ddof=0)), 6)}
            for m in metric_cols
        },
        "pooled_oof_by_seed": {},
    }
    for seed, g in df_oof.groupby("seed"):
        summary["pooled_oof_by_seed"][str(int(seed))] = {
            k: round(float(v), 6) for k, v in compute_metrics(g["y_true"].values, g["y_pred"].values).items()
        }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    logger.info("=== FINAL SUMMARY (mean ± std across runs) ===")
    for m in metric_cols:
        ms = summary["mean_std_across_runs"][m]
        logger.info(f"  {m:10s}: {ms['mean']:.4f} ± {ms['std']:.4f}")
    logger.info(f"Saved results to: {out_dir}")


if __name__ == "__main__":
    main()

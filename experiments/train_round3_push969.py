"""Round 3 push toward >= 0.96900 without overwriting previous saved progress.

Adds 2 genuinely complementary models on the exact same 5-fold StratifiedKFold:
  1. PyTorch Tabular Residual MLP with Entity Embeddings (GPU, non-tree family!)
  2. CatBoost depth=9, border_count=254, l2_leaf_reg=15 (GPU, higher granularity)

Loads the 6 saved OOF/test arrays from artifacts_ensemble/saved_096859_096825/
and writes brand-new outputs:
  - artifacts_ensemble/oof_mlp_resnet.npy / test_mlp_resnet.npy
  - artifacts_ensemble/oof_cat_d9_b254.npy / test_cat_d9_b254.npy
  - artifacts_ensemble/submission_ensemble_8model.csv
  - artifacts_ensemble/ensemble_8model_summary.json
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from train_round2_fast import (
    CONST_COLS,
    DATA_DIR,
    DATE_COL,
    ID_COL,
    N_SPLITS,
    OUT_DIR,
    RANDOM_STATE,
    TARGET,
    build_rich_features,
    compute_oof_te,
)

warnings.filterwarnings("ignore")
BACKUP_DIR = OUT_DIR / "saved_096859_096825"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        hidden_dim: int = 384,
        n_blocks: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embs = nn.ModuleList()
        emb_total = 0
        for card in cat_cardinalities:
            dim = min(32, max(4, (card + 1) // 2))
            self.embs.append(nn.Embedding(card, dim))
            emb_total += dim
        self.input_layer = nn.Sequential(
            nn.Linear(n_num + emb_total, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.blocks = nn.Sequential(*[ResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        if len(self.embs) > 0:
            emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
            x = torch.cat([x_num, *emb_list], dim=1)
        else:
            x = x_num
        h = self.input_layer(x)
        h = self.blocks(h)
        return self.head(h).squeeze(1)


def train_mlp_fold(
    X_tr_num: np.ndarray,
    X_tr_cat: np.ndarray,
    y_tr: np.ndarray,
    X_va_num: np.ndarray,
    X_va_cat: np.ndarray,
    y_va: np.ndarray,
    X_te_num: np.ndarray,
    X_te_cat: np.ndarray,
    cat_cards: list[int],
    seed: int,
    epochs: int = 18,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Median imputation + RobustScaler + clip (fit on train fold only)
    med = np.nanmedian(X_tr_num, axis=0)
    med = np.where(np.isnan(med), 0.0, med)

    def prep(arr: np.ndarray) -> np.ndarray:
        a = arr.copy()
        inds = np.isnan(a)
        if inds.any():
            a[inds] = np.take(med, np.where(inds)[1])
        return a

    tr_n = prep(X_tr_num)
    va_n = prep(X_va_num)
    te_n = prep(X_te_num)

    scaler = RobustScaler()
    tr_n = np.clip(scaler.fit_transform(tr_n), -8.0, 8.0).astype(np.float32)
    va_n = np.clip(scaler.transform(va_n), -8.0, 8.0).astype(np.float32)
    te_n = np.clip(scaler.transform(te_n), -8.0, 8.0).astype(np.float32)

    tr_ds = TensorDataset(
        torch.from_numpy(tr_n),
        torch.from_numpy(X_tr_cat.astype(np.int64)),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    va_num_t = torch.from_numpy(va_n).to(DEVICE)
    va_cat_t = torch.from_numpy(X_va_cat.astype(np.int64)).to(DEVICE)
    te_num_t = torch.from_numpy(te_n).to(DEVICE)
    te_cat_t = torch.from_numpy(X_te_cat.astype(np.int64)).to(DEVICE)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = TabularResNet(n_num=tr_n.shape[1], cat_cardinalities=cat_cards, hidden_dim=384, n_blocks=3, dropout=0.28).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.BCEWithLogitsLoss()
    use_amp = DEVICE.type == "cuda"
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_ep = 0
    best_va = np.zeros(len(y_va), dtype=np.float64)
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        for bn, bc, by in tr_loader:
            bn = bn.to(DEVICE, non_blocking=True)
            bc = bc.to(DEVICE, non_blocking=True)
            by = by.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(bn, bc)
                loss = crit(logits, by)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            amp_scaler.step(opt)
            amp_scaler.update()
        sched.step()

        model.eval()
        preds_va = []
        with torch.no_grad():
            for i in range(0, len(va_num_t), 4096):
                with torch.amp.autocast("cuda", enabled=use_amp):
                    lg = model(va_num_t[i : i + 4096], va_cat_t[i : i + 4096])
                preds_va.append(torch.sigmoid(lg).float().cpu().numpy())
        pv = np.concatenate(preds_va)
        auc = float(roc_auc_score(y_va, pv))
        if auc > best_auc:
            best_auc = auc
            best_ep = ep
            best_va = pv
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    preds_te = []
    with torch.no_grad():
        for i in range(0, len(te_num_t), 4096):
            with torch.amp.autocast("cuda", enabled=use_amp):
                lg = model(te_num_t[i : i + 4096], te_cat_t[i : i + 4096])
            preds_te.append(torch.sigmoid(lg).float().cpu().numpy())
    pt = np.concatenate(preds_te)
    return best_va, pt, best_auc, best_ep


def main() -> None:
    t0 = time.time()
    print(f"Using device: {DEVICE}", flush=True)
    print("Loading train.csv.zip and test.csv.zip ...", flush=True)
    train_raw = pd.read_csv(DATA_DIR / "train.csv.zip")
    test_raw = pd.read_csv(DATA_DIR / "test.csv.zip")
    test_ids = test_raw[ID_COL].values

    print("Building rich feature matrix ...", flush=True)
    X_base, X_test_base, y, te_cols = build_rich_features(train_raw, test_raw)
    cat_str_tr = X_base.attrs["cat_str"]
    cat_str_te = X_test_base.attrs["cat_str"]

    # Identify original categorical columns for entity embeddings (factorized >= 0)
    raw_obj_cols = [c for c in train_raw.select_dtypes(include="object").columns if c not in (DATE_COL,) and c not in CONST_COLS and c in X_base.columns]
    # Add Field10? No, Field10 is numeric float now
    emb_cols = [c for c in raw_obj_cols if c in X_base.columns]
    num_cols_base = [c for c in X_base.columns if c not in emb_cols]

    # Build clean integer arrays for embeddings (shift min to 0)
    X_emb_tr = np.zeros((len(X_base), len(emb_cols)), dtype=np.int64)
    X_emb_te = np.zeros((len(X_test_base), len(emb_cols)), dtype=np.int64)
    cat_cards: list[int] = []
    for i, c in enumerate(emb_cols):
        tr_vals = X_base[c].to_numpy(dtype=np.int64)
        te_vals = X_test_base[c].to_numpy(dtype=np.int64)
        max_v = int(max(tr_vals.max(), te_vals.max()))
        X_emb_tr[:, i] = np.clip(tr_vals, 0, max_v)
        X_emb_te[:, i] = np.clip(te_vals, 0, max_v)
        cat_cards.append(max_v + 1)

    print(f"Rich matrix: {X_base.shape} | emb_cols={len(emb_cols)} | num_base={len(num_cols_base)} | TE={len(te_cols)}", flush=True)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(X_base, y))

    oof_mlp = np.zeros(len(X_base), dtype=np.float64)
    test_mlp = np.zeros(len(X_test_base), dtype=np.float64)
    oof_c9 = np.zeros(len(X_base), dtype=np.float64)
    test_c9 = np.zeros(len(X_test_base), dtype=np.float64)
    f_mlp, f_c9 = [], []

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        tf = time.time()
        print(f"\n================ FOLD {fold}/{N_SPLITS} ================", flush=True)
        te_tr, te_va, te_te = compute_oof_te(
            cat_str_tr.iloc[tr_idx].reset_index(drop=True),
            y.iloc[tr_idx].reset_index(drop=True),
            cat_str_tr.iloc[va_idx].reset_index(drop=True),
            cat_str_te,
            te_cols,
            smoothing=20.0,
        )
        X_tr = pd.concat([X_base.iloc[tr_idx].reset_index(drop=True), te_tr], axis=1)
        X_va = pd.concat([X_base.iloc[va_idx].reset_index(drop=True), te_va], axis=1)
        X_te = pd.concat([X_test_base.reset_index(drop=True), te_te], axis=1)
        y_tr = y.iloc[tr_idx].to_numpy()
        y_va = y.iloc[va_idx].to_numpy()

        # 1. PyTorch Tabular ResNet (GPU, NON-TREE diversity!)
        X_tr_num = np.hstack([X_base[num_cols_base].iloc[tr_idx].to_numpy(dtype=np.float32), te_tr.to_numpy(dtype=np.float32)])
        X_va_num = np.hstack([X_base[num_cols_base].iloc[va_idx].to_numpy(dtype=np.float32), te_va.to_numpy(dtype=np.float32)])
        X_te_num = np.hstack([X_test_base[num_cols_base].to_numpy(dtype=np.float32), te_te.to_numpy(dtype=np.float32)])
        pm_va, pm_te, am, best_ep = train_mlp_fold(
            X_tr_num, X_emb_tr[tr_idx], y_tr,
            X_va_num, X_emb_tr[va_idx], y_va,
            X_te_num, X_emb_te, cat_cards,
            seed=RANDOM_STATE + 700 + fold,
            epochs=18, batch_size=1024,
        )
        oof_mlp[va_idx] = pm_va
        test_mlp += pm_te / N_SPLITS
        f_mlp.append(am)
        print(f"  [MLP-ResNet] AUC={am:.5f} (best_ep={best_ep})", flush=True)

        # 2. CatBoost depth=9, border_count=254 (GPU)
        m_c9 = CatBoostClassifier(
            iterations=6500,
            learning_rate=0.022,
            depth=9,
            border_count=254,
            l2_leaf_reg=15.0,
            random_strength=1.5,
            eval_metric="AUC",
            task_type="GPU",
            random_seed=RANDOM_STATE + 900 + fold,
            early_stopping_rounds=220,
            verbose=False,
        )
        m_c9.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True, verbose=False)
        pc9 = m_c9.predict_proba(X_va)[:, 1]
        oof_c9[va_idx] = pc9
        test_c9 += m_c9.predict_proba(X_te)[:, 1] / N_SPLITS
        ac9 = float(roc_auc_score(y_va, pc9))
        f_c9.append(ac9)
        print(f"  [CAT-d9-b254] AUC={ac9:.5f} (best_iter={m_c9.get_best_iteration()}) | fold={time.time()-tf:.1f}s", flush=True)

    np.save(OUT_DIR / "oof_mlp_resnet.npy", oof_mlp)
    np.save(OUT_DIR / "test_mlp_resnet.npy", test_mlp)
    np.save(OUT_DIR / "oof_cat_d9_b254.npy", oof_c9)
    np.save(OUT_DIR / "test_cat_d9_b254.npy", test_c9)

    # Blend all 8 models (loading Round 1 & 2 from untouched backup!)
    names = [
        "xgb_d6", "lgb_l63", "cat_d6",
        "cat_d8_rich", "xgb_d8_rich", "lgb_w127_rich",
        "mlp_resnet", "cat_d9_b254",
    ]
    oofs = [
        np.load(BACKUP_DIR / "oof_xgb.npy"),
        np.load(BACKUP_DIR / "oof_lgb.npy"),
        np.load(BACKUP_DIR / "oof_cat.npy"),
        np.load(BACKUP_DIR / "oof_cat_d8_rich.npy"),
        np.load(BACKUP_DIR / "oof_xgb_d8_rich.npy"),
        np.load(BACKUP_DIR / "oof_lgb_w127_rich.npy"),
        oof_mlp,
        oof_c9,
    ]
    tests = [
        np.load(BACKUP_DIR / "test_xgb.npy"),
        np.load(BACKUP_DIR / "test_lgb.npy"),
        np.load(BACKUP_DIR / "test_cat.npy"),
        np.load(BACKUP_DIR / "test_cat_d8_rich.npy"),
        np.load(BACKUP_DIR / "test_xgb_d8_rich.npy"),
        np.load(BACKUP_DIR / "test_lgb_w127_rich.npy"),
        test_mlp,
        test_c9,
    ]

    print("\n================ ALL 8 MODELS OOF AUC ================", flush=True)
    for n, o in zip(names, oofs):
        print(f"  {n:15s}: {roc_auc_score(y, o):.5f}", flush=True)

    O = np.vstack(oofs)
    T = np.vstack(tests)
    x0 = np.array([0.07, 0.10, 0.20, 0.30, 0.01, 0.01, 0.06, 0.25])

    def neg_auc_prob(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, 1.0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        return -float(roc_auc_score(y, w @ O))

    res_p = minimize(neg_auc_prob, x0=x0, method="Nelder-Mead", options={"maxiter": 600})
    wp = np.clip(res_p.x, 0.0, 1.0)
    wp = wp / wp.sum()
    auc_wp = float(roc_auc_score(y, wp @ O))
    test_wp = wp @ T

    eps = 1e-6
    OL = logit(np.clip(O, eps, 1 - eps))
    TL = logit(np.clip(T, eps, 1 - eps))

    def neg_auc_logit(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, 1.0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        return -float(roc_auc_score(y, expit(w @ OL)))

    res_l = minimize(neg_auc_logit, x0=x0, method="Nelder-Mead", options={"maxiter": 600})
    wl = np.clip(res_l.x, 0.0, 1.0)
    wl = wl / wl.sum()
    auc_wl = float(roc_auc_score(y, expit(wl @ OL)))
    test_wl = expit(wl @ TL)

    print(f"\n  8-model Opt Prob Blend  AUC: {auc_wp:.5f} | {dict(zip(names, np.round(wp, 3).tolist()))}", flush=True)
    print(f"  8-model Opt Logit Blend AUC: {auc_wl:.5f} | {dict(zip(names, np.round(wl, 3).tolist()))}", flush=True)

    if auc_wl >= auc_wp:
        best_name, best_auc, best_test, best_w = "logit_8model", auc_wl, test_wl, wl
    else:
        best_name, best_auc, best_test, best_w = "prob_8model", auc_wp, test_wp, wp

    sub_path = OUT_DIR / "submission_ensemble_8model.csv"
    pd.DataFrame({ID_COL: test_ids, TARGET: best_test}).to_csv(sub_path, index=False)

    summary = {
        "previous_saved_best": {"cv": 0.96804, "public_lb": 0.96859, "private_lb": 0.96825},
        "single_models_oof_auc": {n: round(float(roc_auc_score(y, o)), 5) for n, o in zip(names, oofs)},
        "fold_aucs_round3": {
            "mlp_resnet": [round(v, 5) for v in f_mlp],
            "cat_d9_b254": [round(v, 5) for v in f_c9],
        },
        "blend_prob_oof_auc": round(auc_wp, 5),
        "blend_logit_oof_auc": round(auc_wl, 5),
        "best_blend": best_name,
        "best_weights": {n: round(float(w), 4) for n, w in zip(names, best_w)},
        "best_oof_auc": round(best_auc, 5),
        "delta_vs_prev_cv": round(best_auc - 0.96804, 5),
        "elapsed_seconds": round(time.time() - t0, 1),
        "submission_path": str(sub_path),
    }
    (OUT_DIR / "ensemble_8model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n==> BEST 8-MODEL BLEND: {best_name} | 5-fold OOF ROC-AUC = {best_auc:.5f} (delta={summary['delta_vs_prev_cv']:+.5f})", flush=True)
    print(f"Saved: {sub_path} ({summary['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

"""Shared feature engineering and leak-free out-of-fold target encoding utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TARGET = "QuoteConversion_Flag"
ID_COL = "QuoteNumber"
DATE_COL = "Original_Quote_Date"
CONST_COLS = ["PropertyField6", "GeographicField10A"]


def clean_base_frame(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str], int]:
    """Drop ID/target/constants, parse Field10, and clean whitespace strings."""
    n_train = len(train_df)
    drop_train = [c for c in [TARGET, ID_COL] if c in train_df.columns]
    if test_df is not None:
        drop_test = [c for c in [ID_COL] if c in test_df.columns]
        full = pd.concat(
            [train_df.drop(columns=drop_train), test_df.drop(columns=drop_test)],
            axis=0,
            ignore_index=True,
        )
    else:
        full = train_df.drop(columns=drop_train).reset_index(drop=True)

    full = full.drop(columns=[c for c in CONST_COLS if c in full.columns])

    if "Field10" in full.columns:
        full["Field10"] = (
            full["Field10"].astype(str).str.replace(",", "", regex=False).astype(np.float32)
        )

    obj_cols = full.select_dtypes(include="object").columns.tolist()
    if DATE_COL in obj_cols:
        obj_cols.remove(DATE_COL)
    for c in obj_cols:
        s = full[c].astype(str).str.strip()
        full[c] = s.where(full[c].notna() & (s != ""), other="__MISSING__")

    return full, obj_cols, n_train


def build_ablation_matrices(
    train_df: pd.DataFrame,
    stage: str = "full",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[str]]:
    """Build feature matrix for ablation stages on train_df only.

    Stages (cumulative):
      - 'raw':       cleaned base features (ordinal-encoded categoricals)
      - 'dates_cnt': + calendar features + row/group sentinel & summary counts
      - 'ab_diffs':  + A-B pair differences & near-duplicate differences
      - 'full':      + frequency encoding + interaction keys (TE added inside CV fold)
    """
    valid_stages = ("raw", "dates_cnt", "ab_diffs", "full")
    if stage not in valid_stages:
        raise ValueError(f"stage must be one of {valid_stages}, got {stage!r}")

    y = train_df[TARGET].astype(int).reset_index(drop=True)
    full, obj_cols, _ = clean_base_frame(train_df, test_df=None)

    dt = pd.to_datetime(full[DATE_COL])
    full = full.drop(columns=[DATE_COL])
    num_cols = [c for c in full.columns if c not in obj_cols]

    new_cols: dict[str, np.ndarray] = {}
    if stage in ("dates_cnt", "ab_diffs", "full"):
        min_dt = dt.min()
        new_cols["Quote_Year"] = dt.dt.year.astype(np.int16).to_numpy()
        new_cols["Quote_Month"] = dt.dt.month.astype(np.int8).to_numpy()
        new_cols["Quote_Day"] = dt.dt.day.astype(np.int8).to_numpy()
        new_cols["Quote_Weekday"] = dt.dt.weekday.astype(np.int8).to_numpy()
        new_cols["Quote_DayOfYear"] = dt.dt.dayofyear.astype(np.int16).to_numpy()
        new_cols["Quote_WeekOfYear"] = dt.dt.isocalendar().week.astype(np.int16).to_numpy()
        new_cols["Quote_DaysSinceStart"] = (dt - min_dt).dt.days.astype(np.int16).to_numpy()
        new_cols["Quote_IsWeekend"] = (dt.dt.weekday >= 5).astype(np.int8).to_numpy()
        doy = new_cols["Quote_DayOfYear"]
        new_cols["Quote_DOY_Sin"] = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
        new_cols["Quote_DOY_Cos"] = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)

        num_arr = full[num_cols].to_numpy(dtype=np.float32)
        new_cols["row_nan_count"] = np.isnan(num_arr).sum(axis=1).astype(np.float32)
        new_cols["row_neg1_count"] = (num_arr == -1).sum(axis=1).astype(np.float32)
        new_cols["row_zero_count"] = (num_arr == 0).sum(axis=1).astype(np.float32)
        new_cols["row_cnt_25"] = (num_arr == 25).sum(axis=1).astype(np.float32)
        new_cols["row_cnt_1"] = (num_arr == 1).sum(axis=1).astype(np.float32)

        for pfx in ["GeographicField", "PersonalField", "PropertyField", "SalesField", "CoverageField"]:
            gcols = [c for c in num_cols if c.startswith(pfx)]
            if gcols:
                garr = full[gcols].to_numpy(dtype=np.float32)
                new_cols[f"neg1_cnt_{pfx}"] = (garr == -1).sum(axis=1).astype(np.float32)
                new_cols[f"zero_cnt_{pfx}"] = (garr == 0).sum(axis=1).astype(np.float32)
                new_cols[f"cnt25_{pfx}"] = (garr == 25).sum(axis=1).astype(np.float32)
                gclean = np.where(garr == -1, np.nan, garr)
                new_cols[f"gmean_{pfx}"] = np.nanmean(gclean, axis=1).astype(np.float32)
                new_cols[f"gstd_{pfx}"] = np.nanstd(gclean, axis=1).astype(np.float32)

    if stage in ("ab_diffs", "full"):
        col_set = set(full.columns)
        for c in sorted(num_cols):
            if c.endswith("A"):
                partner = c[:-1] + "B"
                if partner in col_set:
                    a = full[c].to_numpy(dtype=np.float32)
                    b = full[partner].to_numpy(dtype=np.float32)
                    diff = np.where((a == -1) | (b == -1), np.nan, a - b).astype(np.float32)
                    if np.nanstd(diff) > 0:
                        new_cols[f"diff_{c[:-1]}"] = diff

        extra_pairs = [
            ("PersonalField1", "PersonalField2"),
            ("PersonalField27", "PersonalField28"),
            ("GeographicField8A", "GeographicField6A"),
            ("GeographicField8A", "GeographicField11A"),
            ("SalesField4", "SalesField5"),
            ("PersonalField9", "PersonalField12"),
        ]
        for c1, c2 in extra_pairs:
            if c1 in col_set and c2 in col_set:
                a = full[c1].to_numpy(dtype=np.float32)
                b = full[c2].to_numpy(dtype=np.float32)
                new_cols[f"diff_{c1}_{c2}"] = np.where((a == -1) | (b == -1), np.nan, a - b).astype(np.float32)

    te_cols: list[str] = []
    cat_str_df = pd.DataFrame(index=full.index)
    if stage == "full":
        inter_defs = [
            ("Field6", "CoverageField8"),
            ("Field6", "GeographicField64"),
            ("SalesField7", "PropertyField37"),
            ("PersonalField16", "PersonalField17"),
            ("PropertyField37", "PropertyField34"),
            ("Field6", "SalesField7"),
            ("CoverageField8", "CoverageField9"),
            ("GeographicField64", "PropertyField37"),
            ("PersonalField18", "PersonalField19"),
            ("PropertyField37", "SalesField5"),
            ("PropertyField29", "PropertyField37"),
        ]
        te_cols = list(obj_cols)
        str_buf: dict[str, pd.Series] = {c: full[c].astype(str) for c in obj_cols}
        for c1, c2 in inter_defs:
            if c1 in full.columns and c2 in full.columns:
                name = f"int_{c1}_{c2}"
                str_buf[name] = full[c1].astype(str) + "_" + full[c2].astype(str)
                te_cols.append(name)
        cat_str_df = pd.DataFrame(str_buf, index=full.index)

        for c in te_cols:
            vc = cat_str_df[c].value_counts(dropna=False)
            new_cols[f"freq_{c}"] = cat_str_df[c].map(vc).astype(np.float32).to_numpy()

    for c in obj_cols:
        codes, _ = pd.factorize(full[c], sort=True)
        full[c] = codes.astype(np.float32)

    if new_cols:
        full = pd.concat([full, pd.DataFrame(new_cols, index=full.index)], axis=1)

    for c in full.columns:
        if full[c].dtype == np.float64:
            full[c] = full[c].astype(np.float32)

    return full.reset_index(drop=True), y, cat_str_df.reset_index(drop=True), te_cols


def compute_oof_target_encoding(
    cat_tr: pd.DataFrame,
    y_tr: pd.Series,
    cat_va: pd.DataFrame,
    te_cols: list[str],
    cat_te: pd.DataFrame | None = None,
    smoothing: float = 20.0,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute leak-free smoothed target encoding using inner 5-fold on train fold."""
    prior = float(y_tr.mean())
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    inner_splits = list(inner_skf.split(cat_tr, y_tr))

    tr_te = pd.DataFrame(index=cat_tr.index)
    va_te = pd.DataFrame(index=cat_va.index)
    te_te = pd.DataFrame(index=cat_te.index) if cat_te is not None else None

    for c in te_cols:
        col_name = f"te_{c}"
        oof_vals = np.full(len(cat_tr), prior, dtype=np.float32)
        for itr, iva in inner_splits:
            stats = y_tr.iloc[itr].groupby(cat_tr[c].iloc[itr]).agg(["count", "mean"])
            smooth = (stats["count"] * stats["mean"] + smoothing * prior) / (stats["count"] + smoothing)
            oof_vals[iva] = cat_tr[c].iloc[iva].map(smooth).fillna(prior).to_numpy(dtype=np.float32)
        tr_te[col_name] = oof_vals

        full_stats = y_tr.groupby(cat_tr[c]).agg(["count", "mean"])
        full_smooth = (full_stats["count"] * full_stats["mean"] + smoothing * prior) / (
            full_stats["count"] + smoothing
        )
        va_te[col_name] = cat_va[c].map(full_smooth).fillna(prior).to_numpy(dtype=np.float32)
        if te_te is not None and cat_te is not None:
            te_te[col_name] = cat_te[c].map(full_smooth).fillna(prior).to_numpy(dtype=np.float32)

    if te_te is not None:
        return tr_te, va_te, te_te
    return tr_te, va_te

# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 5D - gated multi-view feature fusion (candidate C of Step 5). Development data only.

Frozen backbones (Stage 17E / 17F-B / 5B checkpoints of the same seed) give one embedding per view:
  W  whole_224 CNN penultimate features,  L  DINOv2-LoRA CLS (384),  X  ctx_224 CNN penultimate features.
Embeddings are extracted once (no augmentation) and cached. Trainable part (per seed):
  z_k = Linear(dim_k -> 256)(standardised embedding_k);  g = softmax(Linear(K*256 -> K)([z_1..z_K]));
  h = sum_k g_k z_k;  head: Linear(256,128) - LayerNorm - GELU - Dropout - Linear(128,2).
Training: train split only; sampler and class-weighted cross entropy with label smoothing 0.03 as in Stage 17E;
AdamW (weight decay 1e-4), batch 64, <= 60 epochs, patience 10, early stopping on S (0.4 AUC + 0.3 BA + 0.2 F1 + 0.1 MCC,
threshold 0.5 per epoch as in 17E); final threshold tuned on validation with the Stage 17F-C rule.
Grid (fixed in ADIM5_ON_KAYIT.md): dropout {0.3, 0.5} x lr {1e-3, 3e-4}; variants C2 = {W*, L*}, C3 = {W*, L*, X*}.
No UDIAT / BUS-UCLM data are read by the training mode.

  python stage5d_gated_fusion.py extract      # embeddings of the development pool (W*, L*, X* if Stage 5B finished)
  python stage5d_gated_fusion.py train        # grid x variants x 5 seeds
"""

from datetime import datetime
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import stage17f_c_development_only_late_fusion as fc
import stage17e_development_only_cnn_baselines as e17
import stage17h_single_locked_udiat_external_evaluation as h
import stage5c_candidates as c5

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
EMB_DIR = EXP / "stage5d_embeddings"
SEEDS = fc.SEED_LIST
GRID = [{"dropout": d, "lr": lr} for d in (0.3, 0.5) for lr in (1e-3, 3e-4)]
MAX_EPOCHS, PATIENCE, BATCH, WD, LS, D_MODEL = 60, 10, 64, 1e-4, 0.03, 256
SEED_OFFSET = 0
h.NUM_WORKERS = 2            # commit memory of this PC is limited; loading only, no effect on the embeddings
h.PERSISTENT_WORKERS = False


# ------------------------------------------------------------------ branches
def pick_branches(records_df):
    """W*, L*, X*: best (validation S, five-seed mean) in their group."""
    agg = fc.aggregate_model_records(records_df)
    cnn = agg[agg["family"] == "CNN"]
    w = cnn[cnn["model_id"].str.endswith("::whole_224")].sort_values("val_score_mean", ascending=False).iloc[0]["model_id"]
    l = agg[agg["family"] == "LORA"].sort_values("val_score_mean", ascending=False).iloc[0]["model_id"]
    xs = cnn[cnn["model_id"].str.endswith("::ctx_224")]
    # X* only once the whole of Stage 5B finished (3 families x 5 seeds); a partial set must not influence the choice
    complete = len(xs) == 3 and (xs["n_seeds"] == len(SEEDS)).all()
    x = xs.sort_values("val_score_mean", ascending=False).iloc[0]["model_id"] if complete else None
    return {"W": w, "L": l, "X": x}, agg


def branch_path_col(model_id):
    if model_id.startswith("LORA::"):
        return "roi_224_path"
    return None  # CNN: from result.json


@torch.no_grad()
def extract_embeddings(model_id, seed, records_df, df, device):
    """Embedding of every row of df for the given branch model and seed (float32, N x D)."""
    r = fc.get_record(records_df, model_id, seed)
    result = h.read_json(Path(r["result_json_path"]))
    if model_id.startswith("CNN::"):
        name = result["model_name"]
        path_col = result["path_col"]
        model = h.build_cnn_model(name)
        model = h.load_model_state(model, result["best_checkpoint"], device)
        if name == "resnet50":
            model.fc = nn.Identity()
        elif name == "efficientnet_b0":
            model.classifier = nn.Identity()
        elif name == "convnext_tiny":
            model.classifier[2] = nn.Identity()
        else:
            raise ValueError(name)
        fwd = model
    elif model_id.startswith("LORA::"):
        path_col = "roi_224_path"
        model = h.build_lora_model(result["config"], device)
        model = h.load_model_state(model, result["best_checkpoint"], device)
        fwd = model.backbone
    else:
        raise ValueError(model_id)
    fwd.to(device).eval()
    if path_col not in df.columns:
        raise KeyError(f"{path_col} missing")
    loader = h.make_image_loader(df, path_col, 32)
    out, order = [], []
    for images, _, idx in loader:
        f = fwd(images.to(device, non_blocking=True))
        out.append(f.float().cpu().numpy())
        order.append(idx.numpy())
    emb = np.concatenate(out, 0)
    order = np.concatenate(order, 0)
    assert np.array_equal(order, np.arange(len(df)))
    del model, fwd
    torch.cuda.empty_cache()
    return emb.astype(np.float32)


def emb_path(model_id, seed):
    return EMB_DIR / (model_id.replace("::", "__") + f"__seed{seed}.npy")


def get_dev_df():
    run = Path((EXP / "LATEST_STAGE5A_CROPS.txt").read_text(encoding="utf-8").strip())
    df = pd.read_csv(run / "manifests" / "development_manifest_v3.csv", encoding="utf-8-sig")
    return df[df["split"].isin(["train", "val", "test"])].reset_index(drop=True)


def do_extract():
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    records_df, runs = c5.build_records(include_ctx=True)
    branches, _ = pick_branches(records_df)
    df = get_dev_df()
    device = torch.device("cuda")
    print("branches:", branches, flush=True)
    (EMB_DIR / "branches.json").write_text(json.dumps(branches, indent=2), encoding="utf-8")
    for k, mid in branches.items():
        if mid is None:
            print(f"[skip] {k}: not available yet")
            continue
        for seed in SEEDS:
            p = emb_path(mid, seed)
            if p.exists():
                continue
            t0 = time.time()
            emb = extract_embeddings(mid, seed, records_df, df, device)
            np.save(p, emb)
            print(f"[extract] {k} {mid} seed={seed} {emb.shape} {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ model
class GatedFusion(nn.Module):
    def __init__(self, dims, dropout, d=D_MODEL):
        super().__init__()
        self.k = len(dims)
        self.proj = nn.ModuleList([nn.Linear(dim, d) for dim in dims])
        self.gate = nn.Linear(d * self.k, self.k)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 2))

    def forward(self, xs):
        z = [p(x) for p, x in zip(self.proj, xs)]
        g = torch.softmax(self.gate(torch.cat(z, dim=1)), dim=1)
        hdn = sum(g[:, i:i + 1] * z[i] for i in range(self.k))
        return self.head(hdn), g


def standardizer(train_arrays):
    mu = [a.mean(0, keepdims=True) for a in train_arrays]
    sd = [a.std(0, keepdims=True) + 1e-6 for a in train_arrays]
    return mu, sd


def to_t(arrs, device):
    return [torch.tensor(a, dtype=torch.float32, device=device) for a in arrs]


@torch.no_grad()
def predict(model, xs):
    model.eval()
    logits, g = model(xs)
    return F.softmax(logits, dim=1)[:, 1].cpu().numpy(), g.cpu().numpy()


def train_one(variant, branch_ids, cfg, seed, df, device):
    """Returns (result dict, per-split probabilities, gates, model, standardizer)."""
    split = df["split"].values
    ytr = df.loc[split == "train", "binary_label"].astype(int).values
    yva = df.loc[split == "val", "binary_label"].astype(int).values
    yte = df.loc[split == "test", "binary_label"].astype(int).values
    embs = [np.load(emb_path(m, seed)) for m in branch_ids]
    mu, sd = standardizer([e[split == "train"] for e in embs])
    norm = [(e - m) / s for e, m, s in zip(embs, mu, sd)]
    tr = to_t([n[split == "train"] for n in norm], device)
    va = to_t([n[split == "val"] for n in norm], device)
    te = to_t([n[split == "test"] for n in norm], device)

    torch.manual_seed(seed + SEED_OFFSET)
    np.random.seed(seed + SEED_OFFSET)
    model = GatedFusion([e.shape[1] for e in embs], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=WD)
    counts = np.bincount(ytr, minlength=2).astype(np.float64)
    cw = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)
    sw = torch.tensor((1.0 / np.maximum(counts, 1.0))[ytr], dtype=torch.float64, device=device)
    y_t = torch.tensor(ytr, dtype=torch.long, device=device)
    n = len(ytr)

    best, best_state, best_ep, no_imp = -1.0, None, 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        idx = torch.multinomial(sw, n, replacement=True)
        for s in range(0, n, BATCH):
            b = idx[s:s + BATCH]
            logits, _ = model([x[b] for x in tr])
            loss = F.cross_entropy(logits, y_t[b], weight=cw, label_smoothing=LS)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        pv, _ = predict(model, va)
        m = fc.compute_metrics_from_probs(yva, pv, threshold=0.5, prefix="")
        score = fc.val_selection_score(m, prefix="")
        if score > best + 1e-9:
            best, best_ep, no_imp = score, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break
    model.load_state_dict(best_state)
    pv, gv = predict(model, va)
    pt, gt = predict(model, te)
    thr, rule = fc.select_threshold_on_val(yva, pv)
    mv = fc.compute_metrics_from_probs(yva, pv, threshold=thr, prefix="val_tuned_")
    mt = fc.compute_metrics_from_probs(yte, pt, threshold=thr, prefix="development_test_tuned_")
    res = {"variant": variant, "model_ids": " || ".join(branch_ids), "seed": seed, "dropout": cfg["dropout"], "lr": cfg["lr"],
           "best_epoch": best_ep, "epochs_ran": ep, "threshold": thr, "threshold_rule": rule,
           "final_val_selection_score_tuned": fc.val_selection_score(mv, prefix="val_tuned_")}
    res.update(mv)
    res.update(mt)
    return res, {"val": pv, "test": pt}, {"val": gv, "test": gt}, model, (mu, sd)


def do_train():
    run_dir = EXP / "stage5d_gated_fusion_outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    (run_dir / "tables").mkdir(parents=True)
    records_df, runs = c5.build_records(include_ctx=True)
    branches, _ = pick_branches(records_df)
    df = get_dev_df()
    device = torch.device("cuda")
    variants = {"C2": [branches["W"], branches["L"]]}
    if branches["X"] is not None:
        variants["C3"] = [branches["W"], branches["L"], branches["X"]]
    (run_dir / "run_config.json").write_text(json.dumps({
        "stage": "stage5d_gated_fusion", "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "branches": branches,
        "variants": variants, "grid": GRID, "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch": BATCH, "weight_decay": WD,
        "label_smoothing": LS, "d_model": D_MODEL, "uses_udiat_or_bus_uclm": False, "source_runs": runs}, indent=2), encoding="utf-8")
    rows = []
    gate_rows = []
    t0 = time.time()
    for vname, ids in variants.items():
        for gi, cfg in enumerate(GRID):
            for seed in SEEDS:
                res, probs, gates, model, (mu, sd) = train_one(vname, ids, cfg, seed, df, device)
                cfg_name = f"{vname}_do{cfg['dropout']}_lr{cfg['lr']}"
                res["fusion_id"] = f"C_GATED::{cfg_name}"
                res["fusion_type"] = f"C_GATED_{vname}"
                res["n_models"] = len(ids)
                res["weights"] = json.dumps([])
                rows.append(res)
                d = run_dir / "runs" / f"{cfg_name}__seed{seed}"
                (d / "predictions").mkdir(parents=True)
                for split_name, fname in (("val", "val_predictions.csv"), ("test", "development_test_predictions.csv")):
                    sub = df[df["split"] == split_name]
                    out = pd.DataFrame({"image_path": sub["image_path"].values, "y_true": sub["binary_label"].astype(int).values,
                                        "prob_malignant": probs[split_name]})
                    for i in range(gates[split_name].shape[1]):
                        out[f"gate_{'WLX'[i]}"] = gates[split_name][:, i]
                    out.to_csv(d / "predictions" / fname, index=False)
                torch.save({"state_dict": model.state_dict(), "dims": [int(np.load(emb_path(m, seed)).shape[1]) for m in ids],
                            "dropout": cfg["dropout"], "branch_model_ids": ids, "mu": [x.tolist() for x in mu],
                            "sd": [x.tolist() for x in sd]}, d / "model.pt")
                (d / "result.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
                print(f"[{vname} do={cfg['dropout']} lr={cfg['lr']} seed={seed}] S={res['final_val_selection_score_tuned']:.4f} "
                      f"valAUC={res['val_tuned_auc']:.4f} ep={res['best_epoch']} ({time.time() - t0:.0f}s)", flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(run_dir / "tables" / "per_seed_results.csv", index=False, encoding="utf-8-sig")
    agg = fc.aggregate_fusion_results(per)
    agg.to_csv(run_dir / "tables" / "aggregate_results.csv", index=False, encoding="utf-8-sig")
    sel = []
    for vname in variants:
        a = agg[agg["fusion_type"] == f"C_GATED_{vname}"].sort_values(
            ["final_val_selection_score_tuned_mean", "val_tuned_auc_mean"], ascending=False)
        sel.append(a.iloc[0])
    pd.DataFrame(sel).to_csv(run_dir / "tables" / "selected_per_variant.csv", index=False, encoding="utf-8-sig")
    low = per[per["val_tuned_auc"] < 0.70]
    if len(low):
        (run_dir / "STOP_val_auc_below_0.70.txt").write_text(low.to_string(), encoding="utf-8")
        raise SystemExit("STOP: a gated run has validation AUC < 0.70")
    (run_dir / "RUN_COMPLETED.flag").write_text("ok", encoding="utf-8")
    (EXP / "LATEST_STAGE5D_GATED_FUSION.txt").write_text(str(run_dir), encoding="utf-8")
    print(agg[["fusion_id", "final_val_selection_score_tuned_mean", "val_tuned_auc_mean", "development_test_tuned_auc_mean"]].to_string(index=False))
    print(f"[DONE] {run_dir}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"extract": do_extract, "train": do_train}[sys.argv[1]]()

# -*- coding: utf-8 -*-
"""
Step 6 - assembles DuoFusion_revizyon_paketi_v3 (tables, figures, provenance). Reporting only.

  python adim6_package.py <output_dir>
Collects the Step 6 tables from the LATEST_ADIM6_* pointers, draws the figures from those tables (no titles, 300 dpi PNG, Okabe-Ito colours with
distinct markers), copies the pre-registration, the experiment log and the duplicate-audit review figures, and writes README_PACKAGE.md with the commit,
environment and input runs. Missing optional pieces (6.7) are skipped with a note.
"""

from datetime import datetime
from pathlib import Path
import json
import os
import platform
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
HERE = Path(__file__).resolve().parent
SET_STYLE = {"internal_test": ("Internal test", "#D55E00", "o"), "BUS-UCLM": ("BUS-UCLM (primary external)", "#009E73", "D"),
             "UDIAT": ("UDIAT (secondary external)", "#000000", "s")}


def pointer(name):
    f = EXP / name
    return Path(f.read_text(encoding="utf-8").strip()) if f.exists() else None


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig")


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9.5, "legend.fontsize": 8, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[FIGURE]", path.name, flush=True)


def fig_ablation(t):
    order = ["R vs RXL", "X vs RXL", "L vs RXL", "RX vs RXL", "RL vs RXL", "XL vs RXL"]
    names = {"R": "ConvNeXt ROI", "X": "ConvNeXt context", "L": "DINOv2-LoRA", "RX": "ROI + context", "RL": "ROI + LoRA", "XL": "context + LoRA"}
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ypos = np.arange(len(order))[::-1]
    off = {"internal_test": 0.24, "BUS-UCLM": 0.0, "UDIAT": -0.24}
    for s, (lab, col, mk) in SET_STYLE.items():
        for c, y in zip(order, ypos):
            r = t[(t["set"] == s) & (t["comparison"] == c)].iloc[0]
            filled = r["delong_p_holm"] < 0.05
            ax.errorbar(r["auc_diff"], y + off[s], xerr=[[r["auc_diff"] - r["cluster_boot_diff_ci_low"]], [r["cluster_boot_diff_ci_high"] - r["auc_diff"]]],
                        fmt=mk, color=col, mfc=col if filled else "white", mec=col, ms=6, capsize=2.5, lw=1.2, label=lab if c == order[0] else None)
    ax.axvline(0, color="0.3", lw=0.9, ls=":")
    ax.set_yticks(ypos)
    ax.set_yticklabels([names[c.split(" ")[0]] for c in order])
    ax.set_xlabel("AUC difference to the locked model (sub-model − locked), cluster-bootstrap 95% CI\nfilled marker: Holm-adjusted DeLong p < 0.05")
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    return fig


def fig_operating_points(t):
    ops = list(dict.fromkeys(t["operating_point"]))
    short = {ops[0]: "locked\n0.575", ops[1]: "sens ≥ 0.90\n0.28", ops[2]: "sens ≥ 0.95\n0.14"}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True)
    for ax, (m, lab) in zip(axes, [("sensitivity", "Sensitivity"), ("specificity", "Specificity")]):
        for k, (s, (sl, col, mk)) in enumerate(SET_STYLE.items()):
            for i, op in enumerate(ops):
                r = t[(t["set"] == s) & (t["operating_point"] == op)].iloc[0]
                x = i + (k - 1) * 0.22
                ax.errorbar(x, r[m], yerr=[[r[m] - r[m + "_ci_low"]], [r[m + "_ci_high"] - r[m]]], fmt=mk, color=col, mfc="white" if s == "UDIAT" else col,
                            mec=col, ms=6, capsize=2.5, lw=1.2, label=sl if i == 0 else None)
        ax.set_xticks(range(len(ops)))
        ax.set_xticklabels([short[o] for o in ops])
        ax.set_ylabel(lab + " (95% CI)")
        ax.set_ylim(0.4, 1.03)
        ax.set_xlabel("Operating point (threshold chosen on validation)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


def fig_models(h65, h66):
    rows = []
    for t_ in (h65, h66):
        if t_ is None:
            continue
        for _, r in t_[t_["set"] != "validation"].iterrows():
            if pd.notna(r.get("auc_diff_vs_locked")):
                rows.append(r)
    d = pd.DataFrame(rows)
    names = list(dict.fromkeys(d["ensemble" if "ensemble" in d.columns else "model"].fillna(d.get("model"))))
    key = lambda r: r["ensemble"] if isinstance(r.get("ensemble"), str) else r["model"]
    d["name"] = d.apply(key, axis=1)
    names = list(dict.fromkeys(d["name"]))
    fig, ax = plt.subplots(figsize=(8.2, 0.9 + 0.75 * len(names)))
    ypos = np.arange(len(names))[::-1]
    off = {"internal_test": 0.24, "BUS-UCLM": 0.0, "UDIAT": -0.24}
    for s, (lab, col, mk) in SET_STYLE.items():
        for n, y in zip(names, ypos):
            r = d[(d["set"] == s) & (d["name"] == n)]
            if r.empty:
                continue
            r = r.iloc[0]
            filled = r["delong_p_holm"] < 0.05
            ax.errorbar(r["auc_diff_vs_locked"], y + off[s], xerr=[[r["auc_diff_vs_locked"] - r["cluster_boot_diff_ci_low"]], [r["cluster_boot_diff_ci_high"] - r["auc_diff_vs_locked"]]],
                        fmt=mk, color=col, mfc=col if filled else "white", mec=col, ms=6, capsize=2.5, lw=1.2, label=lab if n == names[0] else None)
    ax.axvline(0, color="0.3", lw=0.9, ls=":")
    ax.set_yticks(ypos)
    ax.set_yticklabels([n.replace(" (Al-Tam-style)", "\n(Al-Tam-style)") for n in names], fontsize=8)
    ax.set_xlabel("AUC difference to the locked fusion (model − locked), cluster-bootstrap 95% CI\nfilled marker: Holm-adjusted DeLong p < 0.05")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


def fig_cost(t):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    names = [n.split(" (")[0].replace("Locked fusion", "Locked fusion (15 models)") if n.startswith("Locked") else n for n in t["configuration"]]
    y = np.arange(len(t))[::-1]
    ax = axes[0]
    ax.barh(y - 0.2, t["gpu_fp32_ms_mean"], 0.38, xerr=t["gpu_fp32_ms_sd"], color="#0072B2", ecolor="0.2", capsize=2, label="GPU fp32", hatch="//", edgecolor="white")
    ax.barh(y + 0.2, t["cpu_fp32_ms_mean"], 0.38, xerr=t["cpu_fp32_ms_sd"], color="#E69F00", ecolor="0.2", capsize=2, label="CPU fp32 (28 threads)", hatch="..", edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xlabel("Latency per image, batch 1 (ms, mean ± SD)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax = axes[1]
    ax.barh(y, t["params_total_M"], 0.55, color="0.75", edgecolor="0.2", label="total")
    ax.barh(y, t["params_trainable_M"], 0.55, color="#009E73", edgecolor="0.2", hatch="xx", label="trainable (as trained)")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("Parameters (millions)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    return fig


def fig_67(t):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    sets = ["internal_test", "BUS-UCLM", "UDIAT"]
    for i, s in enumerate(sets):
        a = t[(t["set"] == s) & t["model"].str.startswith("Locked")].iloc[0]["auc"]
        b = t[(t["set"] == s) & t["model"].str.startswith("Retrained")].iloc[0]["auc"]
        lab, col, mk = SET_STYLE[s]
        ax.plot([i, i], [a, b], color=col, lw=1.4)
        ax.plot([i], [a], marker="o", ms=8, mfc="white", mec=col, mew=1.6, ls="none", label="Locked model" if i == 0 else None)
        ax.plot([i], [b], marker=mk, ms=8, mfc=col, mec=col, ls="none", label="Retrained without conflicting images" if i == 0 else None)
    ax.set_xticks(range(3))
    ax.set_xticklabels([SET_STYLE[s][0].replace(" (primary external)", "\n(primary external)").replace(" (secondary external)", "\n(secondary external)") for s in sets])
    ax.set_ylabel("AUC")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def md_note(title, text):
    return f"# {title}\n\n{text}\n"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\Alper\Desktop\DuoFusion_revizyon_paketi_v3")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output directory is not empty, refusing to overwrite: {out}")
    style()
    (out / "tablolar").mkdir(parents=True)
    (out / "sekiller").mkdir()
    runs, skipped = {}, []
    table_specs = [("61", "tablo_ablasyon_grup_bootstrap_holm"), ("62", "tablo_alternatif_esikler"), ("63", "tablo_veri_setleri_arasi_kopya"),
                   ("64", "tablo_hesaplama_maliyeti"), ("65", "tablo_homojen_topluluk"), ("66", "tablo_ayni_protokol_literatur"),
                   ("67", "tablo_etiket_celiskisi_duyarlilik")]
    contents = []
    for num, base in table_specs:
        d = pointer(f"LATEST_ADIM6_{num}.txt")
        if d is None or not (d / f"{base}.csv").exists():
            skipped.append(num)
            continue
        runs[num] = d
        for ext in ("csv", "md"):
            shutil.copy2(d / f"{base}.{ext}", out / "tablolar" / f"{base}.{ext}")
        contents.append(f"- tablolar/{base}.csv / .md (6.{num[1]}, kaynak `{d.name}`)")
        for extra in ("tablo_ayni_protokol_literatur_secim.csv", "environment.json", "manuel_kontrol_listesi.csv", "near_duplicate_rule_hits.csv", "exact_copies.csv"):
            if (d / extra).exists():
                shutil.copy2(d / extra, out / "tablolar" / extra)
                contents.append(f"- tablolar/{extra}")
    if "63" in runs and (runs["63"] / "sekil_supheli_ciftler").exists():
        shutil.copytree(runs["63"] / "sekil_supheli_ciftler", out / "sekil_supheli_ciftler")
        contents.append("- sekil_supheli_ciftler/ (6.3 şüpheli çiftlerin yan yana görselleri)")

    figs = []
    if "61" in runs:
        save(fig_ablation(rd(runs["61"] / "tablo_ablasyon_grup_bootstrap_holm.csv")), out / "sekiller" / "sekil1_ablasyon_auc_farki_grup_bootstrap.png")
        figs.append("sekil1_ablasyon_auc_farki_grup_bootstrap.png (6.1)")
    if "62" in runs:
        save(fig_operating_points(rd(runs["62"] / "tablo_alternatif_esikler.csv")), out / "sekiller" / "sekil2_alternatif_esikler.png")
        figs.append("sekil2_alternatif_esikler.png (6.2)")
    if "64" in runs:
        save(fig_cost(rd(runs["64"] / "tablo_hesaplama_maliyeti.csv")), out / "sekiller" / "sekil3_hesaplama_maliyeti.png")
        figs.append("sekil3_hesaplama_maliyeti.png (6.4)")
    if "65" in runs:
        save(fig_models(rd(runs["65"] / "tablo_homojen_topluluk.csv"), rd(runs["66"] / "tablo_ayni_protokol_literatur.csv") if "66" in runs else None),
             out / "sekiller" / "sekil4_homojen_ve_literatur_modelleri_kilitliye_gore.png")
        figs.append("sekil4_homojen_ve_literatur_modelleri_kilitliye_gore.png (6.5, 6.6)")
    if "67" in runs:
        save(fig_67(rd(runs["67"] / "tablo_etiket_celiskisi_duyarlilik.csv")), out / "sekiller" / "sekil5_etiket_celiskisi_duyarlilik.png")
        figs.append("sekil5_etiket_celiskisi_duyarlilik.png (6.7)")

    for f_ in ("ADIM6_ON_KAYIT.md", "yeniden_deney_gunlugu_v3.md", "ADIM6_SONUC_RAPORU.md"):
        if (PROJECT_ROOT / f_).exists():
            shutil.copy2(PROJECT_ROOT / f_, out / f_)
    (out / "kod").mkdir()
    for f_ in sorted(HERE.glob("adim6_*.py")):
        shutil.copy2(f_, out / "kod" / f_.name)

    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", str(HERE), *a], stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    dirty = g("status", "--porcelain", "--untracked-files=no")
    info = {"created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "command": "python adim6_package.py " + str(out),
            "git": {"branch": g("rev-parse", "--abbrev-ref", "HEAD"), "commit": g("rev-parse", "HEAD"), "dirty": None if dirty is None else bool(dirty)},
            "python": platform.python_version(), "inputs": {k: str(v) for k, v in runs.items()}, "skipped_tables": skipped,
            "locked_model": "Step 5 lock run_20261215_171808 (unchanged)"}
    (out / "paket_bilgisi.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# DuoFusion-BUS Adım 6 sonuç paketi (v3)", "", f"Oluşturulma: {info['created_at']}", "", "## Kaynak bilgisi", "",
             f"- Komut: `{info['command']}` (cwd `{HERE}`)", f"- `DUOFUSION_PROJECT_ROOT={PROJECT_ROOT}`",
             f"- Git dalı `{info['git']['branch']}`, commit `{info['git']['commit']}` (kirli ağaç: {info['git']['dirty']})", f"- Python {info['python']}",
             "- Kilitli model: Adım 5 kilidi `run_20261215_171808`, değiştirilmedi.", "", "## Kurallar", "",
             "- Özgün, v2 ve mevcut Adım 5 çıktılarına yazılmadı; yeni çıktılar `deneyler\\adim6_*` altında.",
             "- BUS-UCLM ve UDIAT hiçbir eşik, ağırlık, hiperparametre veya model seçiminde kullanılmadı; yeni eşikler yalnızca doğrulamada seçildi.",
             "- Yeni karşılaştırma modellerinin yapılandırmaları eğitimden önce `ADIM6_ON_KAYIT.md` dosyasına yazıldı.", "", "## İçerik", ""] + contents
    lines += ["", "Şekiller (300 dpi, başlıksız, renk körü dostu):"] + [f"- sekiller/{f_}" for f_ in figs]
    lines += ["- ADIM6_SONUC_RAPORU.md (özet rapor), ADIM6_ON_KAYIT.md, yeniden_deney_gunlugu_v3.md (günlük), kod/ (Adım 6 betikleri), paket_bilgisi.json"]
    if skipped:
        lines += ["", f"Not: şu tablolar pakette yok (iş tamamlanmadı): {', '.join(skipped)}"]
    (out / "README_PACKAGE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

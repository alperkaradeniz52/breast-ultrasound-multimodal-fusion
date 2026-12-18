# -*- coding: utf-8 -*-
"""
Revision pipeline runner (Stage 17C -> 17H) for the patient-level re-split.

- Runs every stage with the gleamdr conda Python, DUOFUSION_PROJECT_ROOT = ultrasonMeme_v2.
- Keeps Windows awake while running (SetThreadExecutionState).
- Re-runnable: stages recorded as done in pipeline_state.json are skipped;
  17C/17E/17F-A/17F-B resume inside their own LATEST run after an interruption.
- A failed stage is retried once. Stops (exit code 2) on:
    second failure, CUDA out-of-memory, disk full / < MIN_FREE_GB free,
    any model x seed with development-validation AUC < 0.70,
    UDIAT crops differing from the original Stage 17C crops,
    a 17G lock that reads UDIAT.
- Appends command, start/end, duration, run folder and key results to
  yeniden_deney_gunlugu.md.
"""

import ctypes
import os
import glob
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(os.environ["DUOFUSION_PROJECT_ROOT"])  # project root of this step
REPO = ROOT / "repo"
EXP = ROOT / "deneyler"
LOGS = ROOT / "logs"
STATE = ROOT / "pipeline_state.json"
JOURNAL = ROOT / "yeniden_deney_gunlugu.md"
PY = sys.executable
ORIG_EXP = Path(os.environ.get("DUOFUSION_ORIGINAL_EXPERIMENTS", ""))  # v1 experiment folder, used only to check that UDIAT crops are unchanged
ORIG_17C = ORIG_EXP / "stage17c_roi_crop_qc_outputs" / "run_20260711_192702"

MIN_FREE_GB = 20
AUC_FLOOR = 0.70

STAGES = [
    ("17C", "stage17c_roi_crop_qc.py", "LATEST_STAGE17C_ROI_CROP_QC.txt"),
    ("17D", "stage17d_experiment_plan_lock.py", "LATEST_STAGE17D_EXPERIMENT_PLAN_LOCK.txt"),
    ("17E", "stage17e_development_only_cnn_baselines.py", "LATEST_STAGE17E_DEVELOPMENT_ONLY_CNN_BASELINES.txt"),
    ("17F-A", "stage17f_a_development_only_frozen_foundation_baselines.py", "LATEST_STAGE17F_A_FROZEN_FOUNDATION_BASELINES.txt"),
    ("17F-B", "stage17f_b_development_only_dinov2_lora.py", "LATEST_STAGE17F_B_DINOV2_LORA.txt"),
    ("17F-C", "stage17f_c_development_only_late_fusion.py", "LATEST_STAGE17F_C_LATE_FUSION.txt"),
    ("17G", "stage17g_final_model_lock.py", "LATEST_STAGE17G_FINAL_MODEL_LOCK.txt"),
    ("17H", "stage17h_single_locked_udiat_external_evaluation.py", "LATEST_STAGE17H_LOCKED_UDIAT_EVALUATION.txt"),
]


class Stop(Exception):
    pass


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def journal(text):
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n\n")


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"done": {}, "status": "running"}


def save_state(st):
    STATE.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")


def keep_awake():
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def free_gb():
    return shutil.disk_usage(str(ROOT)).free / 1e9


def latest_run(latest_name):
    p = EXP / latest_name
    if not p.exists():
        return None
    return Path(p.read_text(encoding="utf-8").strip())


def fmt_dur(sec):
    h, r = divmod(int(sec), 3600)
    m, s = divmod(r, 60)
    return f"{h} sa {m} dk {s} sn"


# ------------------------------------------------------------------ checks
def check_17c(run):
    rep = json.loads((run / "STAGE17C_ROI_QC_REPORT.json").read_text(encoding="utf-8"))
    d, u = rep["development"], rep["locked_external_udiat"]
    if d["n_error"] or u["n_error"]:
        raise Stop(f"17C crop errors: dev={d['n_error']} udiat={u['n_error']}")
    # UDIAT crops must be identical to the original Stage 17C crops
    new = sorted(glob.glob(str(run / "crops" / "*" / "locked_external" / "**" / "*.png"), recursive=True))
    old = sorted(glob.glob(str(ORIG_17C / "crops" / "*" / "locked_external" / "**" / "*.png"), recursive=True))
    rel = lambda ps, base: [str(Path(p).relative_to(base)) for p in ps]
    if rel(new, run) != rel(old, ORIG_17C):
        raise Stop("17C UDIAT crop file list differs from the original Stage 17C")
    ndiff = 0
    for a, b in zip(new, old):
        if not np.array_equal(np.asarray(Image.open(a)), np.asarray(Image.open(b))):
            ndiff += 1
    if ndiff:
        raise Stop(f"17C: {ndiff} UDIAT crops differ from the original crops")
    return (f"- Geliştirme: {d['n_ok']}/{d['n_total']} kırpım, hata {d['n_error']}; sınıflar {d['class_counts']}\n"
            f"- UDIAT: {u['n_ok']}/{u['n_total']} kırpım; {len(new)} UDIAT kırpım dosyası özgün 17C kırpımlarıyla piksel düzeyinde aynı.")


def per_seed_auc_check(run, label_cols, stage):
    f = sorted(glob.glob(str(run / "tables" / "*per_seed*.csv")))
    f = [x for x in f if "partial" not in x]
    ps = pd.read_csv(f[0])
    cols = [c for c in label_cols if c in ps.columns]
    low = ps[ps["val_tuned_auc"] < AUC_FLOOR]
    agg_f = [x for x in glob.glob(str(run / "tables" / "*aggregate*.csv")) if "partial" not in x][0]
    agg = pd.read_csv(agg_f)
    acols = [c for c in label_cols if c in agg.columns]
    lines = ["| Model | Val AUC (ort ± ss) | İç test AUC (ort) |", "|---|---|---|"]
    for _, r in agg.sort_values("val_tuned_auc_mean", ascending=False).iterrows():
        lines.append(f"| {' / '.join(str(r[c]) for c in acols)} | {r['val_tuned_auc_mean']:.4f} ± {r['val_tuned_auc_std']:.4f} "
                     f"| {r['development_test_tuned_auc_mean']:.4f} |")
    lines.append(f"\n- Seed bazında en düşük doğrulama AUC: {ps['val_tuned_auc'].min():.4f} (eşik {AUC_FLOOR})")
    if len(low):
        bad = low[cols + ["seed", "val_tuned_auc"]].to_string(index=False)
        journal(f"**{stage} durdurma koşulu: doğrulama AUC < {AUC_FLOOR}**\n```\n{bad}\n```")
        raise Stop(f"{stage}: validation AUC below {AUC_FLOOR}")
    return "\n".join(lines)


def check_17e(run):
    return per_seed_auc_check(run, ["config_name", "view_name"], "17E")


def check_17fa(run):
    return per_seed_auc_check(run, ["feature_name", "mlp_name"], "17F-A")


def check_17fb(run):
    return per_seed_auc_check(run, ["config_name"], "17F-B")


def check_17fc(run):
    agg = pd.read_csv(run / "tables" / "stage17f_c_aggregate_fusion_results.csv")
    agg = agg.sort_values("final_val_selection_score_tuned_mean", ascending=False)
    lines = ["| Füzyon | Val skor | Val AUC | İç test AUC |", "|---|---|---|---|"]
    for _, r in agg.head(5).iterrows():
        lines.append(f"| {r['fusion_id']} | {r['final_val_selection_score_tuned_mean']:.4f} | "
                     f"{r['val_tuned_auc_mean']:.4f} | {r['development_test_tuned_auc_mean']:.4f} |")
    lines.append(f"\n- Aday sayısı: {len(agg)}; türler: {agg['fusion_type'].value_counts().to_dict()}")
    return "\n".join(lines)


def check_17g(run):
    lock = json.loads((run / "STAGE17G_FINAL_MODEL_LOCK.json").read_text(encoding="utf-8"))
    if lock.get("external_udiat_used") is not False:
        raise Stop("17G lock reports UDIAT use")
    specs = "; ".join(f"seed {s['seed']}: {s['weights']}" for s in lock["seed_specs"])
    v = lock["locked_validation_metrics"]
    t = lock["locked_development_test_metrics_report_only"]
    return (f"- Seçilen füzyon: {lock['selected_fusion_id']}\n- Ağırlıklar: {specs}\n"
            f"- Kilitli eşik: {lock['ensemble_rule']['locked_threshold']}\n"
            f"- Doğrulama: AUC {v['locked_val_auc']:.4f}, BA {v['locked_val_balanced_accuracy']:.4f}, "
            f"duyarlılık {v['locked_val_sensitivity_recall']:.4f}, özgüllük {v['locked_val_specificity']:.4f}\n"
            f"- İç test (yalnızca rapor): AUC {t['locked_development_test_auc']:.4f}, "
            f"BA {t['locked_development_test_balanced_accuracy']:.4f}, "
            f"duyarlılık {t['locked_development_test_sensitivity_recall']:.4f}, "
            f"özgüllük {t['locked_development_test_specificity']:.4f}")


def check_17h(run):
    rep = json.loads((run / "STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.json").read_text(encoding="utf-8"))
    m = None
    for k, v in rep.items():
        if isinstance(v, dict) and "udiat_locked_auc" in v:
            m = v
    if m is None:
        return "- 17H tamamlandı (metrikler JSON'da bulunamadı, tablolara bakın)."
    return (f"- UDIAT (ikinci kullanım): AUC {m['udiat_locked_auc']:.4f}, BA {m['udiat_locked_balanced_accuracy']:.4f}, "
            f"duyarlılık {m['udiat_locked_sensitivity_recall']:.4f}, özgüllük {m['udiat_locked_specificity']:.4f}\n"
            f"- Dal bazında olasılıklar: predictions/stage17h_component_udiat_probabilities.csv")


CHECKS = {"17C": check_17c, "17E": check_17e, "17F-A": check_17fa, "17F-B": check_17fb,
          "17F-C": check_17fc, "17G": check_17g, "17H": check_17h}


# ------------------------------------------------------------------ run
def run_stage(name, script, latest_name, st):
    env = dict(**__import__("os").environ)
    env["DUOFUSION_PROJECT_ROOT"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [PY, script]
    for attempt in (1, 2):
        if free_gb() < MIN_FREE_GB:
            raise Stop(f"Free disk below {MIN_FREE_GB} GB ({free_gb():.1f} GB)")
        log = LOGS / f"stage{name.replace('-', '').lower()}_attempt{attempt}_{datetime.now():%Y%m%d_%H%M%S}.log"
        t0 = time.time()
        start = now()
        print(f"[{start}] {name} attempt {attempt}: {script}", flush=True)
        with open(log, "w", encoding="utf-8") as lf:
            rc = subprocess.call(cmd, cwd=str(REPO), env=env, stdout=lf, stderr=subprocess.STDOUT)
        dur = time.time() - t0
        tail = log.read_text(encoding="utf-8", errors="replace")[-4000:]
        run = latest_run(latest_name)
        ok = rc == 0 and run is not None and (run / "RUN_COMPLETED.flag").exists()
        if ok:
            return run, start, now(), dur, log, attempt
        journal(f"### {name} deneme {attempt} BAŞARISIZ ({start} → {now()}, {fmt_dur(dur)})\n"
                f"Komut: `{' '.join(cmd)}` (cwd repo)\nGünlük: `{log}`\nÇıkış kodu: {rc}\n"
                f"```\n{tail[-1500:]}\n```")
        low = tail.lower()
        if "out of memory" in low:
            raise Stop(f"{name}: CUDA out of memory")
        if "no space left" in low or "disk full" in low or "errno 28" in low:
            raise Stop(f"{name}: disk full")
    raise Stop(f"{name}: failed twice")


def main():
    keep_awake()
    st = load_state()
    st["status"] = "running"
    save_state(st)
    only = sys.argv[1:]  # optional stage names
    try:
        for name, script, latest_name in STAGES:
            if only and name not in only:
                continue
            if name in st["done"]:
                print(f"skip {name} (done: {st['done'][name]['run']})")
                continue
            run, start, end, dur, log, attempt = run_stage(name, script, latest_name, st)
            summary = CHECKS[name](run) if name in CHECKS else "- Plan kilidi oluşturuldu."
            journal(f"### Aşama {name} — tamamlandı\n"
                    f"- Komut: `set DUOFUSION_PROJECT_ROOT={ROOT}` ; `{PY} {script}` (cwd `{REPO}`)\n"
                    f"- Başlangıç/bitiş: {start} → {end} ({fmt_dur(dur)}), deneme {attempt}\n"
                    f"- Çıktı klasörü: `{run}`\n- Konsol günlüğü: `{log}`\n{summary}")
            st["done"][name] = {"run": str(run), "start": start, "end": end, "seconds": round(dur)}
            save_state(st)
        st["status"] = "completed"
        save_state(st)
        print("PIPELINE COMPLETED", flush=True)
    except Stop as e:
        st["status"] = f"stopped: {e}"
        save_state(st)
        journal(f"### DURDURULDU ({now()})\nNeden: {e}\nKullanıcı onayı bekleniyor.")
        print(f"STOPPED: {e}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()

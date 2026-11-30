# EIR 위험모형 v1 (2026-10-03) — 교차적합 out-of-fold 위험 점수 + RQ3a 예비 평가
# 설계: 모델별 로지스틱(타깃 = few-shot error_yn), 입력 = h1_level(범주) + dict_oov_yn + dict_oov_ratio
#       + 관측 가능 통제(메뉴명 길이, 업종, 분기). gold 범주 미사용(운영 모형).
#       5-fold 교차적합 — fold는 정규화 메뉴명 그룹 단위로 시드 42 고정, 3모델 공유.
#       동점 처리: 시드 42 고정 미세 지터로 순위 확정 (사전 명세).
# 기준선: random(해석적 기대 20%)
import numpy as np, pandas as pd
import statsmodels.api as sm
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import re
import unicodedata

PROJECT_DIR = Path(__file__).resolve().parents[2]
H1F = PROJECT_DIR / "hypothesis_analysis" / "outputs" / "h1_cue_features_longest_match_audit.xlsx"
H2F = PROJECT_DIR / "hypothesis_analysis" / "outputs" / "h2_oov_features_kiwi_audit.xlsx"
MAIN_FILE = (
    PROJECT_DIR
    / "development_sampling_shot_experiments"
    / "1-7_shot_exam"
    / "outputs"
    / "final_main_analysis_set_7shot_sensitivity.xlsx"
)
PRED_DIR = PROJECT_DIR / "few_shot_exam" / "outputs"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42; K = 5; BUDGET = 0.20
rng = np.random.default_rng(SEED)

# ── 입력 특성 ──────────────────────────────────────────────
wb = pd.ExcelFile(H1F)
h1 = pd.read_excel(wb, sheet_name=[s for s in wb.sheet_names if "feature" in s.lower() or "menu" in s.lower()][0])
idc = [c for c in h1.columns if "sample" in c][0]; lvc = [c for c in h1.columns if "level" in c][0]
h1 = h1[[idc, lvc]].rename(columns={idc:"sample_id", lvc:"h1_level"})
h2 = pd.read_excel(H2F, sheet_name="menu_oov_features")[[
    "sample_id", "dict_oov_yn", "dict_oov_ratio", "no_valid_token_yn"
]]
gold = pd.read_excel(MAIN_FILE, sheet_name="data")
meta = gold[["sample_row_id","menu_name","industry_group","quarter"]].rename(columns={"sample_row_id":"sample_id"})
meta["menu_char_len"] = meta.menu_name.astype(str).str.len()
X = meta.merge(h1, on="sample_id", how="left", validate="one_to_one", indicator="_h1_merge")
if not X["_h1_merge"].eq("both").all():
    raise ValueError(f"Missing H1 features for {(X['_h1_merge'] != 'both').sum()} main samples")
X = X.drop(columns="_h1_merge").merge(
    h2, on="sample_id", how="left", validate="one_to_one", indicator="_h2_merge"
)
if not X["_h2_merge"].eq("both").all():
    raise ValueError(f"Missing H2 features for {(X['_h2_merge'] != 'both').sum()} main samples")
X = X.drop(columns="_h2_merge")
X["dict_oov_yn"] = X.dict_oov_yn.astype(int)
X["dict_oov_ratio"] = pd.to_numeric(X.dict_oov_ratio, errors="coerce").fillna(0)
X["no_valid_token_yn"] = X.no_valid_token_yn.astype(int)

# fold: 정규화 메뉴명 그룹 단위 시드 42 고정, 전 모델 공유
def normalize_menu_group(value):
    text = unicodedata.normalize("NFKC", str(value)).lower()
    return re.sub(r"\s+", "", text).strip()

X["menu_group"] = X.menu_name.map(normalize_menu_group)
groups = np.sort(X.menu_group.unique())
fold_map = dict(zip(rng.permutation(groups), np.arange(len(groups)) % K))
X["fold"] = X.menu_group.map(fold_map)

DESIGN = "C(h1_level) + dict_oov_yn + dict_oov_ratio + no_valid_token_yn + menu_char_len + C(industry_group) + C(quarter)"

def metrics(y, score, tag, jitter_seed=SEED):
    """AUROC(순위 기반)·AUPRC·예산 20% 지표·Brier. 동점은 시드 고정 지터로 순위 확정."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    brier = np.mean((y - score) ** 2)
    j = np.random.default_rng(jitter_seed).uniform(0, 1e-9, len(score))
    s = score + j
    order = np.argsort(-s)
    y_sorted = y[order]
    n, n_pos = len(y), int(np.sum(y))
    k = int(round(n * BUDGET))
    sel = y_sorted[:k]
    recall_k = sel.sum() / n_pos
    prec_k = sel.sum() / k
    lift = recall_k / BUDGET
    # AUROC (Mann-Whitney)
    ranks = pd.Series(s).rank().values
    auroc = (ranks[y==1].sum() - n_pos*(n_pos+1)/2) / (n_pos*(n-n_pos))
    # AUPRC (내림차순 스텝 평균 정밀도)
    cum_pos = np.cumsum(y_sorted)
    prec_at = cum_pos / np.arange(1, n+1)
    auprc = (prec_at * y_sorted).sum() / n_pos
    return dict(signal=tag, n=n, errors=n_pos, AUROC=round(auroc,3), AUPRC=round(auprc,3),
                RecallAt20=round(recall_k,3), PrecAt20=round(prec_k,3), LiftAt20=round(lift,2),
                Brier=round(brier,4))

rows, score_frames = [], []
for model in ["gpt", "claude", "gemini"]:
    pred = pd.read_excel(PRED_DIR / f"{model}_few_shot_main_evaluation_results.xlsx",
                         sheet_name="predictions")[["sample_id","error_yn"]]
    d = X.merge(pred, on="sample_id", how="left", validate="one_to_one", indicator="_pred_merge")
    if not d["_pred_merge"].eq("both").all() or d.error_yn.isna().any():
        raise ValueError(f"Missing prediction labels for {model}")
    d = d.drop(columns="_pred_merge").reset_index(drop=True)
    # 교차적합 OOF 점수
    oof = np.full(len(d), np.nan)
    prevalence_oof = np.full(len(d), np.nan)
    for f in range(K):
        tr, te = d[d.fold != f], d[d.fold == f]
        m = sm.GLM.from_formula(f"error_yn ~ {DESIGN}", data=tr, family=sm.families.Binomial()).fit()
        oof[te.index] = m.predict(te)
        prevalence_oof[te.index] = tr.error_yn.mean()
    d["eir"] = oof
    rows.append(metrics(d.error_yn.values, d.eir.values, f"{model}:EIR"))
    rows.append(dict(signal=f"{model}:random(기대)", n=len(d), errors=int(d.error_yn.sum()),
                     AUROC=0.5, AUPRC=round(d.error_yn.mean(),3), RecallAt20=0.200,
                     PrecAt20=round(d.error_yn.mean(),3), LiftAt20=1.0,
                     Brier=round(np.mean((d.error_yn.values - prevalence_oof) ** 2),4)))
    score_frames.append(d[[
        "sample_id", "menu_name", "menu_group", "fold", "h1_level", "dict_oov_yn",
        "dict_oov_ratio", "no_valid_token_yn", "eir", "error_yn"
    ]].assign(model=model))

res = pd.DataFrame(rows)
res.to_csv(OUT/"rq3a_예비_EIR_vs_기준선.csv", index=False, encoding="utf-8-sig")
scores = pd.concat(score_frames)
scores.to_csv(OUT/"eir_scores_oof_v1.csv", index=False, encoding="utf-8-sig")
print(res.to_string(index=False))
print(f"\n저장: {OUT}/rq3a_예비_EIR_vs_기준선.csv · eir_scores_oof_v1.csv ({len(scores)}행)")

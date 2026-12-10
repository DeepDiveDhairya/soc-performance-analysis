"""SoC Intelligence: OnePlus & SoC Performance Analytics
Streamlit dashboard + ML predictor.

Run from the project folder (the one that contains data/ and model/):
    streamlit run app.py

Uses model/soc_pipeline.pkl if it exists (the pipeline saved from your notebook).
If it does not exist, the app trains the same Random Forest + GridSearchCV pipeline once and saves it.
"""
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(page_title="SoC Intelligence", page_icon="◉", layout="wide",
                   initial_sidebar_state="expanded")

MODEL_PATH = os.path.join("model", "soc_pipeline.pkl")
DEFAULT_NUM = ["nm", "clk", "gcores", "gclk", "year"]
LABELS = {"nm": "Process node (nm)", "clk": "Peak CPU clock (GHz)", "gcores": "GPU cores",
          "gclk": "GPU clock (MHz)", "npu": "NPU (TOPS)", "year": "Release year",
          "maker": "Manufacturer", "antutu": "AnTuTu score", "gb_multi": "Geekbench multi"}
PALETTE = ["#7C5CFF", "#5B8DEF", "#35D0BA", "#FFB84D", "#FF6B8B", "#9AE66E", "#C084FC", "#F59E0B"]
INK, MUTED, GRID = "#F5F7FA", "#8E98A7", "rgba(255,255,255,.06)"

# ───────────────────────────────────────────────────────────── styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea {font-family:'Inter',-apple-system,sans-serif !important;}
.stApp{background:radial-gradient(circle at 85% -5%,rgba(124,92,255,.16),transparent 30%),
 radial-gradient(circle at 0% 25%,rgba(53,208,186,.07),transparent 26%),#090B0F;color:#F5F7FA;}
header[data-testid="stHeader"]{background:transparent;} #MainMenu,footer{visibility:hidden;}
.block-container{max-width:1500px;padding-top:1.6rem;padding-bottom:3rem;}
[data-testid="stSidebar"]{background:#0D1015;border-right:1px solid rgba(255,255,255,.07);}
[data-testid="stSidebar"] [role="radiogroup"]{gap:2px;}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:9px 12px;border-radius:10px;transition:.15s;width:100%;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(255,255,255,.05);}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:linear-gradient(90deg,rgba(124,92,255,.25),rgba(124,92,255,.04));
 box-shadow:inset 2px 0 0 #7C5CFF;}
h1,h2,h3{letter-spacing:-.035em;} h1{font-weight:800;} h2{font-weight:700;} h3{font-weight:600;}
div[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(255,255,255,.06),rgba(255,255,255,.015));
 border:1px solid rgba(255,255,255,.08);border-radius:18px;padding:18px 20px;min-height:118px;box-shadow:0 12px 35px rgba(0,0,0,.2);}
div[data-testid="stMetric"] label,div[data-testid="stMetricLabel"] p{color:#8E98A7 !important;font-size:.74rem !important;text-transform:uppercase;letter-spacing:.09em;}
div[data-testid="stMetricValue"]{font-weight:800;letter-spacing:-.03em;}
.stButton>button,.stDownloadButton>button{border-radius:11px;border:1px solid rgba(255,255,255,.12);background:#171B23;color:#F5F7FA;font-weight:600;transition:.18s;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#7C5CFF;background:#202630;transform:translateY(-1px);}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#7C5CFF,#5B8DEF);border:0;}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px;}
div[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;}
.hero{padding:6px 0 22px;} .eyebrow{color:#8E98A7;font-size:.74rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;margin-bottom:8px;}
.hero-title{font-size:clamp(2rem,4vw,3.3rem);line-height:1.03;font-weight:800;letter-spacing:-.055em;margin:0;}
.grad{background:linear-gradient(90deg,#7C5CFF,#35D0BA);-webkit-background-clip:text;background-clip:text;color:transparent;}
.hero-sub{color:#8E98A7;font-size:1rem;margin-top:12px;max-width:780px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px;}
.chip{border:1px solid rgba(255,255,255,.1);background:rgba(255,255,255,.04);border-radius:999px;padding:5px 12px;font-size:.78rem;color:#C9D1DC;}
.chip b{color:#F5F7FA;}
.kicker{color:#8E98A7;font-size:.72rem;text-transform:uppercase;letter-spacing:.12em;font-weight:700;margin:6px 0 4px;}
.card{background:linear-gradient(145deg,rgba(255,255,255,.055),rgba(255,255,255,.015));border:1px solid rgba(255,255,255,.08);
 border-radius:18px;padding:20px 22px;min-height:168px;box-shadow:0 12px 35px rgba(0,0,0,.18);}
.card .n{font-size:.7rem;color:#8E98A7;letter-spacing:.1em;font-weight:700;} .card .t{font-size:1.02rem;font-weight:700;margin:9px 0 7px;}
.card .x{color:#A8B0BD;font-size:.88rem;line-height:1.55;}
.predict{background:radial-gradient(circle at 92% 8%,rgba(124,92,255,.22),transparent 40%),#11151C;border:1px solid rgba(255,255,255,.09);border-radius:22px;padding:26px 28px;}
.pv{font-size:clamp(2.2rem,5vw,3.8rem);font-weight:800;letter-spacing:-.05em;margin:2px 0;line-height:1.05;}
.tier{display:inline-block;padding:4px 12px;border-radius:999px;font-size:.78rem;font-weight:700;background:rgba(124,92,255,.18);color:#C9BDFF;border:1px solid rgba(124,92,255,.4);}
.muted{color:#8E98A7;} .note{color:#737D8C;font-size:.76rem;}
.brand{font-size:1.2rem;font-weight:800;letter-spacing:-.02em;padding:0 0 18px;} .brand span{color:#8E98A7;font-weight:500;}
.callout{border-left:3px solid #7C5CFF;background:rgba(124,92,255,.07);border-radius:0 12px 12px 0;padding:12px 16px;color:#C3CAD6;font-size:.9rem;}
</style>
""", unsafe_allow_html=True)


# ───────────────────────────────────────────────────────────── helpers
def show(fig, height=390):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=8, r=8, t=48, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE,
        font=dict(family="Inter, sans-serif", color="#AEB7C4"),
        title=dict(font=dict(size=15, color=INK), x=0.01),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor="#171B23", font_size=12, bordercolor="#2A3140"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(255,255,255,.1)")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(255,255,255,.1)")
    try:
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def table(df, height=420, **kw):
    try:
        st.dataframe(df, width="stretch", height=height, hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, height=height, hide_index=True, **kw)


def kicker(text):
    st.markdown(f'<div class="kicker">{text}</div>', unsafe_allow_html=True)


def card(n, title, text):
    return f'<div class="card"><div class="n">{n}</div><div class="t">{title}</div><div class="x">{text}</div></div>'


def tier(pct):
    for cut, name in [(25, "Entry level"), (50, "Mid-range"), (75, "Upper mid-range"), (90, "Flagship")]:
        if pct < cut:
            return name
    return "Ultra flagship"


# ───────────────────────────────────────────────────────────── data + model
@st.cache_data
def load_data():
    soc = pd.read_csv(os.path.join("data", "soc_all.csv"))
    phones = pd.read_csv(os.path.join("data", "oneplus_phones.csv"))
    return soc, phones


def build_pipeline(estimator, num_cols, cat_cols=("maker",)):
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), list(num_cols)),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), list(cat_cols)),
    ])
    return Pipeline([("preprocessor", pre), ("regressor", estimator)])


@st.cache_resource(show_spinner="Preparing the model (first run only)...")
def get_model():
    """Load the notebook's saved pipeline, or train the equivalent one."""
    try:
        return joblib.load(MODEL_PATH), "Loaded from model/soc_pipeline.pkl"
    except Exception:
        df = pd.read_csv(os.path.join("data", "soc_all.csv"))
        d = df[df["antutu"].notna()]
        X, y = d[DEFAULT_NUM + ["maker"]], d["antutu"]
        Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, random_state=42)
        gs = GridSearchCV(build_pipeline(RandomForestRegressor(random_state=42), DEFAULT_NUM),
                          {"regressor__n_estimators": [100, 150, 200], "regressor__max_depth": [10, 20, None],
                           "regressor__min_samples_split": [2, 5]}, cv=3, scoring="r2", n_jobs=-1).fit(Xtr, ytr)
        os.makedirs("model", exist_ok=True)
        joblib.dump(gs.best_estimator_, MODEL_PATH)
        return gs.best_estimator_, "Trained now and saved to model/soc_pipeline.pkl"


soc_df, phones_df = load_data()
bench = soc_df[soc_df["antutu"].notna()].copy()
model, model_origin = get_model()
FEATURES = list(getattr(model, "feature_names_in_", DEFAULT_NUM + ["maker"]))
NUM_FEATS = [f for f in FEATURES if f != "maker"]
MAKERS = sorted(bench["maker"].dropna().unique())
MAKER_COLORS = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(MAKERS)}


@st.cache_resource(show_spinner="Evaluating models...")
def evaluate(_model, n_rows):
    X, y = bench[FEATURES], bench["antutu"]
    out = {}
    # 1) the same hold-out split used in the notebook
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    p = clone(_model).fit(Xtr, ytr).predict(Xte)
    out["holdout"] = dict(r2=r2_score(yte, p), rmse=float(np.sqrt(mean_squared_error(yte, p))), mae=mean_absolute_error(yte, p))
    # 2) 5-fold CV (more stable with only ~184 rows)
    cv = KFold(5, shuffle=True, random_state=42)
    cvp = cross_val_predict(clone(_model), X, y, cv=cv)
    out["cv_pred"] = cvp
    out["cv"] = dict(r2=r2_score(y, cvp), rmse=float(np.sqrt(mean_squared_error(y, cvp))), mae=mean_absolute_error(y, cvp))
    ratio = (y / np.clip(cvp, 1, None)).to_numpy()
    out["band"] = (float(np.quantile(ratio, 0.10)), float(np.quantile(ratio, 0.90)))
    # 3) model comparison with identical preprocessing
    pre = _model.steps[0][1]
    cands = {"Saved Random Forest": clone(_model.steps[-1][1]),
             "Extra Trees": ExtraTreesRegressor(200, random_state=42),
             "Gradient Boosting": GradientBoostingRegressor(random_state=42),
             "Ridge (baseline)": Ridge()}
    try:
        from xgboost import XGBRegressor
        cands["XGBoost"] = XGBRegressor(n_estimators=150, random_state=42, verbosity=0)
    except Exception:
        pass
    rows = []
    for name, est in cands.items():
        pr = cross_val_predict(Pipeline([("preprocessor", clone(pre)), ("regressor", est)]), X, y, cv=cv)
        rows.append(dict(Model=name, R2=r2_score(y, pr), RMSE=float(np.sqrt(mean_squared_error(y, pr))), MAE=mean_absolute_error(y, pr)))
    out["compare"] = pd.DataFrame(rows).sort_values("R2", ascending=False)
    imp = permutation_importance(_model, Xte, yte, n_repeats=10, random_state=0, scoring="r2")
    out["importance"] = pd.DataFrame({"Feature": [LABELS.get(f, f) for f in FEATURES],
                                      "Importance": imp.importances_mean}).sort_values("Importance")
    return out


ev = evaluate(model, len(bench))

# sidebar + hero
with st.sidebar:
    st.markdown('<div class="brand">◉ SoC <span>Intelligence</span></div>', unsafe_allow_html=True)
    page = st.radio("NAVIGATION", ["Overview", "Hardware Analytics", "OnePlus Insights", "Model Lab", "ML Prediction", "Dataset"])
    st.divider()
    st.markdown("**PROJECT**")
    st.markdown('<div class="note">Machine Learning & Hardware Analytics<br>Data: GetTechAPI/TechAPI</div>', unsafe_allow_html=True)
    st.markdown('<div class="note" style="text-align:center;margin-top:44px">SoC Intelligence • Developed by Dhairya Joshi</div>', unsafe_allow_html=True)
    st.write("")
    if st.button("↻ Refresh data"):
        st.cache_data.clear()
        st.rerun()

st.markdown(f"""
<div class="hero"><div class="eyebrow">Hardware Intelligence Platform</div>
<div class="hero-title">OnePlus &amp; SoC<br><span class="grad">Performance Analytics</span></div>
<div class="hero-sub">Explore processor architecture, benchmark performance, OnePlus hardware and ML-powered AnTuTu predictions.</div>
<div class="chips"><span class="chip"><b>{len(bench)}</b> benchmarked chips</span><span class="chip"><b>{bench.maker.nunique()}</b> manufacturers</span>
<span class="chip">Model R² <b>{ev['cv']['r2']:.2f}</b> (5-fold CV)</span><span class="chip"><b>{len(phones_df)}</b> OnePlus models</span></div></div>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════ OVERVIEW
if page == "Overview":
    c = st.columns(4)
    c[0].metric("Total SoCs", f"{len(soc_df):,}")
    c[1].metric("Benchmarked SoCs", f"{len(bench):,}")
    c[2].metric("Avg. AnTuTu", f"{bench.antutu.mean():,.0f}")
    c[3].metric("Model R² (CV)", f"{ev['cv']['r2']:.3f}")
    st.write("")
    kicker("Performance overview")
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        a, b = st.columns([2, 1])
        xcol = a.segmented_control("X axis", ["year", "nm", "clk", "gclk"], default="year", format_func=lambda k: LABELS[k])
        logy = b.toggle("Log scale", value=True)
        xcol = xcol or "year"
        fig = px.scatter(bench, x=xcol, y="antutu", color="maker", color_discrete_map=MAKER_COLORS, hover_name="name",
                         labels=LABELS, log_y=logy, title=f"{LABELS[xcol]} vs AnTuTu")
        fig.update_traces(marker=dict(size=9, opacity=.85, line=dict(width=0)))
        show(fig, 430)
    with right:
        m = bench.groupby("maker", as_index=False)["antutu"].mean().sort_values("antutu")
        fig = px.bar(m, x="antutu", y="maker", orientation="h", color="maker", color_discrete_map=MAKER_COLORS,
                     text_auto=".3s", title="Average AnTuTu by manufacturer", labels=LABELS)
        fig.update_layout(showlegend=False)
        show(fig, 478)

    kicker("Key observations (computed from the data)")
    top = bench.loc[bench.antutu.idxmax()]
    rho = bench[["nm", "antutu"]].corr(method="spearman").iloc[0, 1]
    yr = bench.groupby("year")["antutu"].agg(["median", "size"]).query("size >= 3")
    growth = yr["median"].iloc[-1] / yr["median"].iloc[0]
    i1, i2, i3 = st.columns(3)
    i1.markdown(card("01 / BENCHMARK LEADER", top["name"], f"Highest AnTuTu in the dataset: <b>{top.antutu:,.0f}</b> ({top.maker.title()}, {int(top.year)})."), unsafe_allow_html=True)
    i2.markdown(card("02 / PROCESS NODE", f"Spearman ρ = {rho:.2f}", "Smaller manufacturing nodes go with higher scores. Node shrink is a strong signal, though not the only one."), unsafe_allow_html=True)
    i3.markdown(card("03 / GENERATIONAL GROWTH", f"{growth:.1f}× median score", f"Median AnTuTu rose from {yr['median'].iloc[0]:,.0f} ({int(yr.index[0])}) to {yr['median'].iloc[-1]:,.0f} ({int(yr.index[-1])})."), unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════ HARDWARE ANALYTICS
elif page == "Hardware Analytics":
    kicker("Exploratory analysis")
    st.header("Hardware Performance")
    f1, f2, f3 = st.columns(3)
    sel = f1.multiselect("Manufacturers", MAKERS, placeholder="All manufacturers")
    y0, y1 = int(bench.year.min()), int(bench.year.max())
    yrs = f2.slider("Release year", y0, y1, (y0, y1))
    nmax = float(bench.nm.max())
    nms = f3.slider("Process node (nm)", 1.0, nmax, (1.0, nmax))
    d = bench[bench.year.between(*yrs) & bench.nm.between(*nms)]
    if sel:
        d = d[d.maker.isin(sel)]
    st.caption(f"{len(d):,} records match the current filters.")
    if d.empty:
        st.warning("No chips match these filters.")
        st.stop()
    a, b = st.columns(2, gap="large")
    with a:
        fig = px.scatter(d, x="nm", y="antutu", color="maker", color_discrete_map=MAKER_COLORS, hover_name="name",
                         labels=LABELS, title="Process node vs benchmark")
        fig.update_traces(marker=dict(size=9, opacity=.85))
        show(fig)
    with b:
        fig = px.box(d, x="maker", y="antutu", color="maker", color_discrete_map=MAKER_COLORS, labels=LABELS,
                     title="AnTuTu distribution by manufacturer")
        fig.update_layout(showlegend=False)
        show(fig)
    c, e = st.columns(2, gap="large")
    with c:
        cols = [k for k in ["nm", "clk", "gcores", "gclk", "npu", "year", "antutu"] if k in d.columns]
        fig = px.imshow(d[cols].corr(), text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                        color_continuous_scale=[[0, "#35D0BA"], [.5, "#11151C"], [1, "#7C5CFF"]], title="Hardware correlation matrix")
        show(fig, 430)
    with e:
        t = d.groupby("year", as_index=False).agg(median=("antutu", "median"), q1=("antutu", lambda s: s.quantile(.25)), q3=("antutu", lambda s: s.quantile(.75)))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t.year, y=t.q3, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=t.year, y=t.q1, fill="tonexty", fillcolor="rgba(124,92,255,.18)", line=dict(width=0), name="25–75% range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=t.year, y=t["median"], mode="lines+markers", name="Median", line=dict(color="#7C5CFF", width=3)))
        fig.update_layout(title="AnTuTu trend by release year")
        show(fig, 430)
    g, h = st.columns(2, gap="large")
    with g:
        show(px.histogram(d, x="antutu", nbins=30, labels=LABELS, title="AnTuTu score distribution", color_discrete_sequence=["#5B8DEF"]))
    with h:
        fig = px.scatter(d, x="clk", y="antutu", color="nm", hover_name="name", labels=LABELS, color_continuous_scale="Viridis_r",
                         title="CPU clock vs AnTuTu (colour = process node)")
        fig.update_traces(marker=dict(size=9, opacity=.85))
        show(fig)

# ═════════════════════════════════════════════════════════════ ONEPLUS
elif page == "OnePlus Insights":
    kicker("Brand intelligence")
    st.header("OnePlus Smartphone Insights")
    op = phones_df.merge(soc_df[["slug", "name", "antutu", "nm", "maker"]], left_on="soc", right_on="slug", how="left", suffixes=("", "_soc"))
    op = op.rename(columns={"name_soc": "soc_name"})
    m = st.columns(4)
    m[0].metric("OnePlus models", f"{len(op):,}")
    m[1].metric("With benchmarked SoC", f"{op.antutu.notna().sum():,}")
    m[2].metric("Median RAM", f"{op.ram_gb.median():.0f} GB")
    m[3].metric("Median battery", f"{op.battery_mah.median():,.0f} mAh")
    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        t = op.dropna(subset=["year", "ram_gb"]).groupby("year", as_index=False)["ram_gb"].median()
        fig = px.area(t, x="year", y="ram_gb", markers=True, labels={"ram_gb": "Median RAM (GB)", "year": "Release year"}, title="Median RAM by release year")
        fig.update_traces(line_color="#7C5CFF", fillcolor="rgba(124,92,255,.18)")
        show(fig)
    with b:
        t = op.dropna(subset=["year", "battery_mah"]).groupby("year", as_index=False)["battery_mah"].median()
        fig = px.area(t, x="year", y="battery_mah", markers=True, labels={"battery_mah": "Median battery (mAh)", "year": "Release year"}, title="Median battery by release year")
        fig.update_traces(line_color="#35D0BA", fillcolor="rgba(53,208,186,.15)")
        show(fig)
    c, e = st.columns(2, gap="large")
    s = op.dropna(subset=["antutu", "year"])
    with c:
        if len(s):
            fig = px.scatter(s, x="year", y="antutu", size=s.ram_gb.fillna(s.ram_gb.median()), hover_name="name", hover_data=["soc_name"],
                             labels=LABELS, title="OnePlus SoC performance over time (bubble = RAM)", color_discrete_sequence=["#FFB84D"])
            show(fig)
    with e:
        if len(s):
            tp = s.groupby("soc_name", as_index=False).agg(phones=("name", "count"), antutu=("antutu", "first")).sort_values("antutu").tail(12)
            fig = px.bar(tp, x="antutu", y="soc_name", orientation="h", text_auto=".3s", hover_data=["phones"], title="Top OnePlus SoCs by AnTuTu",
                         labels={"soc_name": "SoC", "antutu": "AnTuTu"}, color_discrete_sequence=["#5B8DEF"])
            show(fig)
    kicker("OnePlus catalogue")
    q = st.text_input("Search by phone or SoC name", placeholder="e.g. 12, Nord, Snapdragon 8")
    cat = op[["name", "year", "soc_name", "antutu", "ram_gb", "battery_mah", "screen_inch", "weight_g"]].sort_values("year", ascending=False)
    if q:
        mask = cat["name"].str.contains(q, case=False, na=False) | cat["soc_name"].str.contains(q, case=False, na=False)
        cat = cat[mask]
    table(cat, 380)

# ═════════════════════════════════════════════════════════════ MODEL LAB
elif page == "Model Lab":
    kicker("Machine learning")
    st.header("Model Lab")
    reg = model.steps[-1][1]
    st.markdown(f'<div class="callout"><b>Model:</b> {type(reg).__name__} inside a preprocessing pipeline (median imputation, scaling, one-hot encoding). '
                f'<b>Features:</b> {", ".join(LABELS.get(f, f) for f in FEATURES)}. <b>Source:</b> {model_origin}.</div>', unsafe_allow_html=True)
    st.write("")
    h, cv = ev["holdout"], ev["cv"]
    k = st.columns(4)
    k[0].metric("R² (hold-out 20%)", f"{h['r2']:.3f}")
    k[1].metric("R² (5-fold CV)", f"{cv['r2']:.3f}")
    k[2].metric("RMSE (CV)", f"{cv['rmse']:,.0f}")
    k[3].metric("MAE (CV)", f"{cv['mae']:,.0f}")
    st.caption("The hold-out split is small. Cross-validation uses fixed parameters selected previously and is not nested or independent validation.")
    a, b = st.columns(2, gap="large")
    with a:
        cmp_ = ev["compare"].sort_values("R2")
        fig = px.bar(cmp_, x="R2", y="Model", orientation="h", text=cmp_["R2"].map("{:.3f}".format), title="Model comparison (5-fold CV R²)",
                     color="R2", color_continuous_scale=[[0, "#2A3140"], [1, "#7C5CFF"]])
        fig.update_layout(coloraxis_showscale=False)
        show(fig)
    with b:
        fig = px.bar(ev["importance"], x="Importance", y="Feature", orientation="h", title="Held-out permutation importance",
                     color_discrete_sequence=["#35D0BA"])
        show(fig)
    c, e = st.columns(2, gap="large")
    with c:
        ap = pd.DataFrame({"Actual": bench.antutu.values, "Predicted": ev["cv_pred"], "SoC": bench.name.values, "Maker": bench.maker.values})
        fig = px.scatter(ap, x="Actual", y="Predicted", color="Maker", color_discrete_map=MAKER_COLORS, hover_name="SoC",
                         log_x=True, log_y=True, title="Actual vs predicted AnTuTu (cross-validated)")
        lim = [ap.Actual.min(), ap.Actual.max()]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfect", line=dict(dash="dash", color="#8E98A7")))
        show(fig, 420)
    with e:
        r = (bench.antutu.values / np.clip(ev["cv_pred"], 1, None))
        fig = px.histogram(x=np.clip(r, 0, 3), nbins=30, labels={"x": "Actual ÷ predicted"}, title="Error ratio (1.0 = perfect)",
                           color_discrete_sequence=["#FFB84D"])
        fig.add_vline(x=1, line_dash="dash", line_color="#8E98A7")
        show(fig, 420)
    st.markdown("**Model comparison table**")
    table(ev["compare"].round({"R2": 3, "RMSE": 0, "MAE": 0}), 240)
    with st.expander("Tuned hyperparameters"):
        st.json({k: (None if v is None else v) for k, v in reg.get_params().items() if k in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "random_state")})

# ═════════════════════════════════════════════════════════════ PREDICTION
elif page == "ML Prediction":
    kicker("Machine learning")
    st.header("Predict SoC AnTuTu Score")
    st.write("Configure a hypothetical SoC and estimate its benchmark performance.")
    PRESETS = {"Custom": None,
               "Flagship, 2024 (4 nm)": dict(p_maker="qualcomm", p_nm=4.0, p_clk=3.3, p_gcores=12, p_gclk=900, p_year=2024),
               "Upper mid-range, 2022 (6 nm)": dict(p_maker="mediatek", p_nm=6.0, p_clk=2.85, p_gcores=9, p_gclk=850, p_year=2022),
               "Budget, 2020 (12 nm)": dict(p_maker="unisoc" if "unisoc" in MAKERS else MAKERS[0], p_nm=12.0, p_clk=1.8, p_gcores=2, p_gclk=650, p_year=2020)}
    defaults = dict(p_maker="qualcomm" if "qualcomm" in MAKERS else MAKERS[0], p_nm=4.0, p_clk=3.2, p_gcores=10, p_gclk=900, p_year=2024)
    for k_, v_ in defaults.items():
        st.session_state.setdefault(k_, v_)

    def apply_preset():
        p = PRESETS[st.session_state["preset"]]
        if p:
            st.session_state.update(p)

    with st.container(border=True):
        st.selectbox("Quick preset", list(PRESETS), key="preset", on_change=apply_preset)
        c1, c2, c3 = st.columns(3)
        with c1:
            maker = st.selectbox("SoC manufacturer", MAKERS, key="p_maker")
            nm = st.number_input("Process node (nm)", 2.0, 28.0, step=1.0, key="p_nm")
        with c2:
            clk = st.number_input("Peak CPU clock (GHz)", 1.0, 5.0, step=0.05, key="p_clk")
            gcores = st.number_input("GPU core count", 1, 32, step=1, key="p_gcores")
        with c3:
            gclk = st.number_input("GPU clock (MHz)", 300, 2000, step=50, key="p_gclk")
            year = st.slider("Release year", 2014, 2027, key="p_year")

    row = {"nm": nm, "clk": clk, "gcores": gcores, "gclk": gclk, "year": year, "maker": maker, "npu": np.nan}
    X1 = pd.DataFrame([row])[FEATURES]
    pred = float(model.predict(X1)[0])
    lo, hi = pred * ev["band"][0], pred * ev["band"][1]
    pct = float((bench.antutu < pred).mean() * 100)

    st.write("")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown(f"""<div class="predict"><div class="kicker">Predicted benchmark</div>
        <div class="pv">{pred:,.0f}</div><div class="muted">Estimated AnTuTu score</div>
        <div style="margin:14px 0 4px"><span class="tier">{tier(pct)}</span></div>
        <div class="muted" style="margin-top:12px">Empirical error range (approx.): <b style="color:#F5F7FA">{lo:,.0f} – {hi:,.0f}</b></div>
        <div class="muted">Beats about <b style="color:#F5F7FA">{pct:.0f}%</b> of the {len(bench)} benchmarked chips.</div></div>""", unsafe_allow_html=True)
        st.write("")
        kicker("Closest real chips")
        near = bench.assign(gap=(bench.antutu - pred).abs()).nsmallest(4, "gap")[["name", "maker", "year", "antutu"]]
        table(near, 178)
    with right:
        s = phones_df.merge(soc_df[["slug", "name", "antutu"]], left_on="soc", right_on="slug", how="left", suffixes=("", "_soc"))
        s = s.dropna(subset=["antutu"]).drop_duplicates("name_soc").nlargest(9, "antutu")
        bars = pd.concat([s[["name_soc", "antutu"]].rename(columns={"name_soc": "Chip"}), pd.DataFrame([{"Chip": "★ Your SoC", "antutu": pred}])]).sort_values("antutu")
        cols = ["#FFB84D" if c_.startswith("★") else "#2F3A52" for c_ in bars.Chip]
        fig = go.Figure(go.Bar(x=bars.antutu, y=bars.Chip, orientation="h", marker_color=cols, text=bars.antutu.map("{:,.0f}".format), textposition="outside"))
        fig.update_layout(title="How it compares with chips used in OnePlus phones", xaxis_title="AnTuTu", margin=dict(r=60))
        show(fig, 430)

    kicker("What-if explorer")
    sweep_defs = {"nm": np.arange(3, 15, 1.0), "clk": np.round(np.arange(1.5, 4.6, 0.1), 2), "gclk": np.arange(400, 1500, 50), "year": np.arange(2016, 2027, 1)}
    sweep_defs = {k_: v_ for k_, v_ in sweep_defs.items() if k_ in FEATURES}
    var = st.segmented_control("Vary one spec, keep the others fixed", list(sweep_defs), default="nm", format_func=lambda k_: LABELS[k_]) or "nm"
    grid = pd.DataFrame([{**row, var: v_} for v_ in sweep_defs[var]])[FEATURES]
    sw = pd.DataFrame({var: sweep_defs[var], "pred": model.predict(grid)})
    fig = px.line(sw, x=var, y="pred", markers=True, labels={var: LABELS[var], "pred": "Predicted AnTuTu"}, title=f"Predicted AnTuTu vs {LABELS[var]}")
    fig.update_traces(line=dict(color="#7C5CFF", width=3))
    fig.add_trace(go.Scatter(x=[row[var]], y=[pred], mode="markers", name="Current", marker=dict(size=13, color="#FFB84D")))
    show(fig, 340)
    st.markdown(f'<div class="note">Estimates come from a model trained on {len(bench)} chips; treat them as approximate. The range uses the spread of cross-validated errors; it is not a calibrated prediction interval. Unknown NPU data is not used by this model.</div>', unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════ DATASET
elif page == "Dataset":
    kicker("Data explorer")
    st.header("Dataset Explorer")
    d = st.columns(4)
    d[0].metric("SoC rows", f"{len(soc_df):,}")
    d[1].metric("SoC columns", f"{soc_df.shape[1]:,}")
    d[2].metric("Phone rows", f"{len(phones_df):,}")
    d[3].metric("Missing SoC cells", f"{int(soc_df.isna().sum().sum()):,}")
    st.write("")
    a, b = st.columns([1, 1.2], gap="large")
    with a:
        miss = (soc_df.isna().mean() * 100).round(1).sort_values().reset_index()
        miss.columns = ["Column", "Missing %"]
        fig = px.bar(miss, x="Missing %", y="Column", orientation="h", title="Missing values by column", color="Missing %",
                     color_continuous_scale=[[0, "#2A3140"], [1, "#FF6B8B"]])
        fig.update_layout(coloraxis_showscale=False)
        show(fig, 470)
    with b:
        choice = st.segmented_control("Dataset", ["SoC dataset", "OnePlus phones"], default="SoC dataset") or "SoC dataset"
        frame = soc_df if choice == "SoC dataset" else phones_df
        table(frame, 380)
        st.download_button(f"Download {choice} (CSV)", frame.to_csv(index=False).encode("utf-8"),
                           "soc_all.csv" if choice == "SoC dataset" else "oneplus_phones.csv", "text/csv")

st.markdown(
    '<div class="note" style="text-align:center;margin-top:44px">'
    'SoC Intelligence • Developed by Dhairya Joshi'
    '</div>',
    unsafe_allow_html=True
)

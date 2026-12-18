from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, GradientBoostingRegressor
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "wage_workers.csv"
YEARS = [str(y) for y in range(2001, 2019)]
PALETTE = {
    "page": "#080f1c", "sidebar": "#0c1728", "panel": "#111f33",
    "panel_soft": "#14243a", "border": "#24354d", "text": "#e7edf7",
    "muted": "#91a1b8", "accent": "#29c8d8", "accent_soft": "#133e4a",
    "green": "#54d6a0", "red": "#f0788c"
}

st.set_page_config(
    page_title="LOW-PAID WORKERS | Data Analytics System",
    page_icon="📊", layout="wide", initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root { color-scheme:dark; }
html, body, [class*="css"] { font-family:Inter,Segoe UI,Arial,sans-serif; }
.stApp { background:#080f1c; color:#e7edf7; }
[data-testid="stHeader"] { background:rgba(8,15,28,.96); }
[data-testid="stToolbar"] { right:1rem; }
[data-testid="stSidebar"] { background:#0c1728; border-right:1px solid #24354d; }
[data-testid="stSidebar"] > div:first-child { padding-top:1.1rem; }
[data-testid="stSidebar"] * { color:#e7edf7; }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3,h4 { color:#e7edf7 !important; letter-spacing:-.025em; }
p, label, .stMarkdown { color:#d5deeb; }
.eyebrow { color:#29c8d8; font-size:10px; font-weight:800; letter-spacing:.15em; text-transform:uppercase; margin-bottom:5px; }
.brand { display:flex; align-items:center; gap:11px; margin:0 0 22px 2px; }
.brand-mark { display:grid; place-items:center; width:36px; height:36px; border-radius:10px; background:#29c8d8; color:#08202a; font-weight:900; font-size:20px; }
.brand-name { font-weight:800; font-size:14px; letter-spacing:.02em; line-height:1.3; color:#e7edf7; }
.brand-sub { color:#91a1b8; font-size:11px; }
.section-label { color:#8296b2; font-size:10px; font-weight:800; letter-spacing:.14em; margin:18px 0 8px; }
.dataset-chip { background:#101e31; border:1px solid #24354d; padding:11px 12px; border-radius:9px; color:#c3cede; font-size:11px; line-height:1.6; }
.dataset-chip b { color:#29c8d8; }
.metric-card { background:#111f33; border:1px solid #24354d; border-radius:10px; padding:16px 17px; min-height:100px; }
.metric-label { color:#91a1b8; font-size:11px; margin-bottom:8px; }
.metric-value { color:#e7edf7; font-size:27px; font-weight:750; letter-spacing:-.04em; line-height:1.1; }
.metric-foot { color:#91a1b8; font-size:10px; margin-top:7px; }
.panel { background:#111f33; border:1px solid #24354d; border-radius:10px; padding:16px 18px; }
.panel-title { color:#e7edf7; font-weight:700; font-size:14px; margin-bottom:3px; }
.panel-sub { color:#91a1b8; font-size:11px; margin-bottom:12px; }
div[data-testid="stMetric"] { background:#111f33; border:1px solid #24354d; padding:14px 16px; border-radius:10px; }
div[data-testid="stMetricLabel"] { color:#91a1b8; }
div[data-testid="stMetricValue"] { color:#e7edf7; }
.stButton button, .stDownloadButton button { background:#133e4a; color:#29c8d8; border:1px solid #236170; border-radius:7px; font-weight:700; }
.stButton button:hover, .stDownloadButton button:hover { background:#195363; color:#fff; border-color:#29c8d8; }
.stSelectbox div[data-baseweb="select"] > div, .stMultiSelect div[data-baseweb="select"] > div { background:#101e31; border-color:#24354d; color:#e7edf7; }
.stRadio label, .stCheckbox label { color:#c3cede !important; }
div[data-testid="stDataFrame"] { border:1px solid #24354d; border-radius:8px; }
hr { border-color:#24354d; }
.stAlert { background:#101e31; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError("The built-in wage_workers.csv file is missing.")
    raw = pd.read_csv(DATA_FILE)
    raw.columns = [str(c).strip() for c in raw.columns]
    if "Category" not in raw or "Indicator" not in raw:
        raise ValueError("The built-in dataset must contain Category and Indicator columns.")
    value_cols = [c for c in raw.columns if str(c).isdigit() and 2001 <= int(c) <= 2018]
    long = raw.melt(
        id_vars=["Category", "Indicator"], value_vars=value_cols,
        var_name="Year", value_name="Value"
    )
    long["Year"] = pd.to_numeric(long["Year"], errors="coerce").astype("Int64")
    long["Value"] = pd.to_numeric(long["Value"], errors="coerce")
    long["Category"] = long["Category"].astype(str).str.strip().str.strip("'").str.strip('"')
    long["Indicator"] = long["Indicator"].astype(str).str.strip().str.strip("'").str.strip('"')
    long = long.dropna(subset=["Category", "Indicator", "Year", "Value"]).copy()
    long["Year"] = long["Year"].astype(int)
    long["Target"] = long.groupby("Indicator")["Value"].transform(
        lambda x: np.where(x > x.median(), "Above Median", "At or Below Median")
    )
    return raw, long

try:
    raw_df, data = load_dataset()
except Exception as exc:
    st.error(f"Unable to load the built-in dataset: {exc}")
    st.stop()

indicators = sorted(data["Indicator"].unique().tolist())
categories = sorted(data["Category"].unique().tolist())
years = sorted(data["Year"].unique().tolist())

# Sidebar
with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-mark">W</div>
      <div><div class="brand-name">LOW-PAID WORKERS</div>
      <div class="brand-sub">Data Analytics System</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="section-label">BUILT-IN DATASET</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="dataset-chip"><b>✓ Dataset loaded</b><br>wage_workers.csv<br>'
        f'{len(data):,} observations · {len(categories)} categories · {len(indicators)} indicators</div>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="section-label">NAVIGATION</div>', unsafe_allow_html=True)
    page = st.radio(
        "NAVIGATION", ["Dashboard", "Data Visualization", "Descriptive Analytics",
        "Predictive Analytics", "Model Evaluation", "Model Comparison", "Data Explorer"],
        label_visibility="collapsed"
    )
    st.markdown('<div class="section-label">DATA FILTERS</div>', unsafe_allow_html=True)
    selected_indicator = st.selectbox("Select indicator", indicators, index=0)
    selected_categories = st.multiselect("Filter categories", categories, default=categories)
    selected_years = st.slider("Year range", min_value=min(years), max_value=max(years),
                               value=(min(years), max(years)))
    st.markdown("---")
    st.caption("Python • Streamlit • Pandas • Scikit-learn")

filtered = data[
    (data["Indicator"] == selected_indicator)
    & (data["Category"].isin(selected_categories))
    & (data["Year"].between(selected_years[0], selected_years[1]))
].copy()

# Shared model data and cached training
@st.cache_data(show_spinner="Training the four classification models...")
def train_classifiers(frame):
    features = ["Category", "Indicator", "Year"]
    X = frame[features].copy()
    y = frame["Target"].copy()
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("There are not enough examples in each target class to train and evaluate models.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, random_state=42, stratify=y
    )
    prep = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), ["Category", "Indicator"]),
        ("year", StandardScaler(), ["Year"])
    ])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced_subsample"),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=.05, max_depth=2, random_state=42)
    }
    results = {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)
        classes = list(pipe.named_steps["model"].classes_)
        positive_index = classes.index("Above Median") if "Above Median" in classes else 1
        results[name] = {
            "pipeline": pipe, "pred": pred, "prob": prob[:, positive_index],
            "classes": classes, "y_test": y_test, "X_test": X_test,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, average="macro", zero_division=0),
            "recall": recall_score(y_test, pred, average="macro", zero_division=0),
            "f1": f1_score(y_test, pred, average="macro", zero_division=0)
        }
        try:
            results[name]["auc"] = roc_auc_score(
                (y_test == "Above Median").astype(int), results[name]["prob"]
            )
        except Exception:
            results[name]["auc"] = np.nan
    return results

@st.cache_data(show_spinner="Training regression models...")
def train_regressors(frame):
    X = frame[["Category", "Indicator", "Year"]].copy()
    y = frame["Value"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42)
    prep = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), ["Category", "Indicator"]),
        ("year", StandardScaler(), ["Year"])
    ])
    estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, learning_rate=.05, max_depth=2, random_state=42)
    }
    out = {}
    for name, est in estimators.items():
        pipe = Pipeline([("preprocess", prep), ("model", est)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        out[name] = {
            "pipeline": pipe, "y_test": y_test, "pred": pred,
            "mae": mean_absolute_error(y_test, pred),
            "rmse": mean_squared_error(y_test, pred) ** .5,
            "r2": r2_score(y_test, pred)
        }
    return out

def header(kicker, title, subtitle):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)

def metric_card(label, value, foot=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>',
        unsafe_allow_html=True
    )

def chart_theme(fig, height=360):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#c3cede", family="Inter"),
        height=height, margin=dict(l=12,r=12,t=28,b=12),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor="#24354d", zerolinecolor="#24354d")
    fig.update_yaxes(gridcolor="#24354d", zerolinecolor="#24354d")
    return fig

def all_model_results():
    try:
        return train_classifiers(data)
    except Exception as e:
        st.warning(f"Model training is unavailable: {e}")
        return {}

# Dashboard
if page == "Dashboard":
    header("OVERVIEW", "Forecasting Low-Paid Workers by Sex", "Overview of the selected wage-worker dataset.")
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("Total observations", f"{len(data):,}", "2001–2018 analysis records")
    with c2: metric_card("Categories", f"{data.Category.nunique()}", "Worker and employment groups")
    with c3: metric_card("Indicators", f"{data.Indicator.nunique()}", "Dataset measures")
    with c4: metric_card("Year coverage", f"{data.Year.min()}–{data.Year.max()}", "18 years of records")
    st.write("")
    left,right = st.columns([1.55,1])
    with left:
        st.markdown('<div class="panel-title">Average recorded value by year</div><div class="panel-sub">Annual mean across the built-in dataset</div>', unsafe_allow_html=True)
        yearly = data.groupby("Year", as_index=False)["Value"].mean()
        fig=px.line(yearly,x="Year",y="Value",markers=True)
        fig.update_traces(line=dict(color="#29c8d8",width=3),marker=dict(size=7))
        st.plotly_chart(chart_theme(fig,330),use_container_width=True)
    with right:
        st.markdown('<div class="panel-title">Selected indicator</div><div class="panel-sub">Average value by category, based on sidebar filters</div>',unsafe_allow_html=True)
        cat=filtered.groupby("Category",as_index=False)["Value"].mean().sort_values("Value")
        fig=px.bar(cat,x="Value",y="Category",orientation="h",text_auto=".1f")
        fig.update_traces(marker_color="#29c8d8",textposition="outside")
        st.plotly_chart(chart_theme(fig,330),use_container_width=True)
    st.markdown('<div class="panel-title">Dataset preview</div><div class="panel-sub">First records from the built-in dataset after the selected filters</div>',unsafe_allow_html=True)
    st.dataframe(filtered.head(12),use_container_width=True,hide_index=True)

elif page == "Data Visualization":
    header("EXPLORE", "Data Visualization", "Explore patterns across indicators, categories, and years.")
    if filtered.empty:
        st.info("No records match the selected filters.")
    else:
        c1,c2=st.columns(2)
        with c1:
            st.markdown('<div class="panel-title">Value by category</div>',unsafe_allow_html=True)
            g=filtered.groupby("Category",as_index=False)["Value"].mean().sort_values("Value",ascending=False)
            f=px.bar(g,x="Category",y="Value",color="Value",color_continuous_scale=["#133e4a","#29c8d8"])
            f.update_xaxes(tickangle=-35)
            st.plotly_chart(chart_theme(f),use_container_width=True)
        with c2:
            st.markdown('<div class="panel-title">Category share of selected records</div>',unsafe_allow_html=True)
            counts=filtered["Category"].value_counts().rename_axis("Category").reset_index(name="Records")
            f=px.pie(counts,names="Category",values="Records",hole=.48)
            st.plotly_chart(chart_theme(f),use_container_width=True)
        st.markdown('<div class="panel-title">Yearly trend by category</div>',unsafe_allow_html=True)
        trend=filtered.groupby(["Year","Category"],as_index=False)["Value"].mean()
        f=px.line(trend,x="Year",y="Value",color="Category",markers=True)
        st.plotly_chart(chart_theme(f,420),use_container_width=True)
        st.markdown('<div class="panel-title">Value distribution</div>',unsafe_allow_html=True)
        f=px.box(filtered,x="Category",y="Value",color="Category",points="outliers")
        f.update_xaxes(tickangle=-35)
        st.plotly_chart(chart_theme(f,400),use_container_width=True)

elif page == "Descriptive Analytics":
    header("DESCRIPTIVE", "Descriptive Analytics", "Statistical summaries and frequency distributions for the selected dataset.")
    if filtered.empty:
        st.info("No records match the selected filters.")
    else:
        num=filtered["Value"]
        c1,c2,c3,c4=st.columns(4)
        with c1: metric_card("Mean",f"{num.mean():,.2f}")
        with c2: metric_card("Median",f"{num.median():,.2f}")
        with c3: metric_card("Minimum",f"{num.min():,.2f}")
        with c4: metric_card("Maximum",f"{num.max():,.2f}")
        st.write("")
        st.markdown('<div class="panel-title">Statistical summary</div>',unsafe_allow_html=True)
        st.dataframe(filtered.groupby("Category")["Value"].agg(["count","mean","median","std","min","max"]).round(3),use_container_width=True)
        c1,c2=st.columns(2)
        with c1:
            f=px.histogram(filtered,x="Value",nbins=15,color_discrete_sequence=["#29c8d8"])
            f.update_layout(title="Distribution of recorded values")
            st.plotly_chart(chart_theme(f),use_container_width=True)
        with c2:
            dist=filtered["Category"].value_counts().reset_index()
            dist.columns=["Category","Count"]
            f=px.bar(dist,x="Category",y="Count",color_discrete_sequence=["#29c8d8"])
            f.update_xaxes(tickangle=-35)
            f.update_layout(title="Records by category")
            st.plotly_chart(chart_theme(f),use_container_width=True)
        st.download_button("Download descriptive summary (CSV)",
            filtered.groupby("Category")["Value"].agg(["count","mean","median","std","min","max"]).reset_index().to_csv(index=False),
            "descriptive_summary.csv","text/csv")

elif page == "Predictive Analytics":
    header("PREDICTIVE", "Predictive Analytics", "Train four classification models to classify observations relative to the median for each indicator.")
    st.info("The target is derived from each indicator's median: Above Median or At or Below Median. Predictor variables are Category, Indicator, and Year; the recorded Value is not used as a predictor.")
    st.markdown('<div class="panel-title">Classification models</div><div class="panel-sub">A stratified 75/25 train-test split with a fixed random seed.</div>',unsafe_allow_html=True)
    results=all_model_results()
    if results:
        rows=[{"Model":n,"Accuracy":r["accuracy"],"Precision":r["precision"],"Recall":r["recall"],"F1-score":r["f1"],"ROC-AUC":r["auc"]} for n,r in results.items()]
        scores=pd.DataFrame(rows).sort_values("Accuracy",ascending=False)
        st.dataframe(scores.style.format({c:"{:.3f}" for c in scores.columns if c!="Model"}),use_container_width=True,hide_index=True)
        st.bar_chart(scores.set_index("Model")[["Accuracy","F1-score"]])
        st.success(f"Best model by accuracy: {scores.iloc[0]['Model']} ({scores.iloc[0]['Accuracy']:.1%})")

elif page == "Model Evaluation":
    header("EVALUATION", "Model Evaluation", "Inspect classification performance, ROC curves, and confusion matrices.")
    results=all_model_results()
    if results:
        model_name=st.selectbox("Select model",list(results.keys()))
        result=results[model_name]
        y_true=(result["y_test"]=="Above Median").astype(int)
        fpr,tpr,_=roc_curve(y_true,result["prob"])
        auc_value=auc(fpr,tpr)
        c1,c2,c3,c4=st.columns(4)
        with c1: metric_card("Accuracy",f'{result["accuracy"]:.1%}')
        with c2: metric_card("Precision",f'{result["precision"]:.1%}')
        with c3: metric_card("Recall",f'{result["recall"]:.1%}')
        with c4: metric_card("F1-score",f'{result["f1"]:.1%}')
        left,right=st.columns(2)
        with left:
            f=go.Figure()
            f.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name=f"ROC (AUC={auc_value:.3f})",line=dict(color="#29c8d8",width=3)))
            f.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Random baseline",line=dict(color="#91a1b8",dash="dash")))
            f.update_layout(title="ROC Curve",xaxis_title="False Positive Rate",yaxis_title="True Positive Rate")
            st.plotly_chart(chart_theme(f),use_container_width=True)
        with right:
            cm=confusion_matrix(result["y_test"],result["pred"],labels=["At or Below Median","Above Median"])
            f=px.imshow(cm,text_auto=True,x=["Predicted: At/Below","Predicted: Above"],y=["Actual: At/Below","Actual: Above"],color_continuous_scale=["#101e31","#29c8d8"])
            f.update_layout(title="Confusion Matrix")
            st.plotly_chart(chart_theme(f),use_container_width=True)
        st.markdown('<div class="panel-title">Classification report</div>',unsafe_allow_html=True)
        report=classification_report(result["y_test"],result["pred"],output_dict=True,zero_division=0)
        st.dataframe(pd.DataFrame(report).T.round(3),use_container_width=True)

elif page == "Model Comparison":
    header("COMPARISON", "Model Comparison", "Compare all four classification algorithms using the same test split.")
    results=all_model_results()
    if results:
        scores=pd.DataFrame([{"Model":n,"Accuracy":r["accuracy"],"Precision":r["precision"],"Recall":r["recall"],"F1-score":r["f1"],"ROC-AUC":r["auc"]} for n,r in results.items()])
        scores=scores.sort_values("Accuracy",ascending=False).reset_index(drop=True)
        scores.insert(0,"Rank",np.arange(1,len(scores)+1))
        st.dataframe(scores.style.format({c:"{:.3f}" for c in scores.columns if c not in ["Rank","Model"]}),use_container_width=True,hide_index=True)
        metric=st.selectbox("Comparison metric",["Accuracy","Precision","Recall","F1-score","ROC-AUC"])
        f=px.bar(scores,x="Model",y=metric,color=metric,color_continuous_scale=["#133e4a","#29c8d8"],text_auto=".3f")
        st.plotly_chart(chart_theme(f,400),use_container_width=True)
        st.download_button("Download model comparison (CSV)",scores.to_csv(index=False),"model_comparison.csv","text/csv")

elif page == "Data Explorer":
    header("DATA", "Data Explorer", "Browse the complete built-in dataset or the currently filtered records.")
    view=st.radio("View",["Filtered records","Complete dataset"],horizontal=True)
    shown=filtered if view=="Filtered records" else data
    st.caption(f"{len(shown):,} records · {shown.shape[1]} columns")
    st.dataframe(shown,use_container_width=True,hide_index=True,height=520)
    st.download_button("Download displayed data (CSV)",shown.to_csv(index=False),"wage_workers_data.csv","text/csv")

st.markdown("---")
st.caption("LOW-PAID WORKERS • Forecasting Low-Paid Workers by Sex • Built with Python, Streamlit, Pandas and Scikit-learn")

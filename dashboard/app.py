import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from itertools import product
from streamlit_option_menu import option_menu
import io
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, roc_auc_score,
    mean_absolute_error, mean_squared_error,
)
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# ===========================================================================
# PAGE CONFIG + GLOBAL THEME
# ===========================================================================
st.set_page_config(page_title="Social Pulse | Growth Dashboard", page_icon="📈", layout="wide")

CAT_FEATURES = ["platform", "content_type", "topic", "language", "region"]
NUM_FEATURES = ["sentiment_score", "hashtag_count", "hour", "weekday_num", "month_num"]
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]
PLATFORM_CONTENT_MAP = {
    "Instagram": ["Post", "Reel"], "YouTube Shorts": ["YouTube Short"],
    "Snapchat": ["Spotlight"], "X": ["Tweet"],
}
PLATFORM_COLORS = {"Instagram": "#E1306C", "YouTube Shorts": "#FF0033",
                    "Snapchat": "#FFFC00", "X": "#0F0F0F"}

REQUIRED_COLUMNS = ["platform", "content_type", "topic", "language", "region", "post_datetime",
                     "hashtags", "views", "likes", "comments", "shares", "engagement_rate",
                     "sentiment_score", "is_viral"]
NUMERIC_REQUIRED = ["views", "likes", "comments", "shares", "engagement_rate", "sentiment_score", "is_viral"]

st.markdown(
    '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css">'
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">',
    unsafe_allow_html=True,
)

st.markdown("""<style>
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header {visibility: hidden;}
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
.kpi-card {
    background: #ffffff; border-radius: 18px; padding: 16px 18px;
    box-shadow: 0 2px 10px rgba(20,20,43,0.06); border: 1px solid #f0f0f5;
    display: flex; align-items: center; gap: 14px; min-height: 92px;
    transition: transform .15s ease, box-shadow .15s ease;
}
.kpi-card:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(20,20,43,0.10); }
.kpi-icon {
    width: 46px; height: 46px; border-radius: 13px; display: flex;
    align-items: center; justify-content: center; font-size: 20px; flex-shrink: 0;
}
.kpi-label { font-size: 12px; color: #8a8a99; font-weight: 600; letter-spacing: .02em; text-transform: uppercase; margin-bottom: 2px; white-space: nowrap; }
.kpi-value { font-size: 20px; color: #17171f; font-weight: 800; line-height: 1.2; word-break: break-word; }
.kpi-sub { font-size: 12px; color: #a3a3af; margin-top: 1px; }
.section-title { font-size: 15px; font-weight: 700; color: #ffffff; margin: 6px 0 10px 0; display: flex; align-items: center; gap: 8px; }
.navbar-brand { background:#ffffff; border-radius:16px; box-shadow:0 2px 10px rgba(20,20,43,0.06); height:52px; display:flex; align-items:center; gap:8px; padding:0 12px; margin-bottom:18px; }
.navbar-brand-icon { width:32px; height:32px; border-radius:9px; background:linear-gradient(135deg,#6C5CE7,#A78BFA); display:flex; align-items:center; justify-content:center; color:white; font-size:15px; flex-shrink:0; }
.navbar-brand-text { font-size:16px; font-weight:800; color:#17171f; white-space:nowrap; }
.empty-state { background: #ffffff; border: 1px dashed #d9d9e6; border-radius: 18px; padding: 46px 30px; text-align: center; color: #6b6b7a; }
.empty-state i { font-size: 40px; color: #A78BFA; }
div[data-baseweb="tab-list"] { gap: 4px; }
div[data-baseweb="popover"] { z-index: 99999 !important; }
ul[data-baseweb="menu"] { z-index: 99999 !important; }
div[data-baseweb="select"] { z-index: 1; }
</style>""", unsafe_allow_html=True)


def kpi_card(icon, label, value, sub="", color="#6C5CE7", tooltip=""):
    title_attr = f'title="{tooltip}"' if tooltip else ""
    st.markdown(f"""
    <div class="kpi-card" {title_attr}>
        <div class="kpi-icon" style="background:{color}1a; color:{color};">
            <i class="bi {icon}"></i>
        </div>
        <div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def section_title(icon, text, color="#6C5CE7"):
    st.markdown(f'<div class="section-title"><i class="bi {icon}" style="color:{color};"></i>{text}</div>',
                unsafe_allow_html=True)


def empty_state(message="Upload a dataset in the Dataset tab to get started."):
    st.markdown(f"""
    <div class="empty-state">
        <i class="bi bi-cloud-upload"></i>
        <p style="margin-top:12px; font-size:15px; font-weight:600; color:#40404d;">No dataset loaded</p>
        <p style="margin:0; font-size:13.5px;">{message}</p>
    </div>
    """, unsafe_allow_html=True)


# ===========================================================================
# VALIDATION
# ===========================================================================
def validate_dataset(new_df):
    """Returns (is_valid, message)."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in new_df.columns]
    if missing_cols:
        return False, ("This doesn't look like a social media performance dataset. "
                        f"Missing required column(s): {', '.join(missing_cols)}.")

    try:
        pd.to_datetime(new_df["post_datetime"])
    except Exception:
        return False, "Column 'post_datetime' could not be parsed as dates."

    bad_numeric = [c for c in NUMERIC_REQUIRED if not pd.api.types.is_numeric_dtype(new_df[c])]
    if bad_numeric:
        return False, f"These columns must be numeric but aren't: {', '.join(bad_numeric)}."

    if len(new_df) == 0:
        return False, "The file has no rows."

    return True, "Looks good!"


def engineer_features(raw):
    d = raw.copy()
    d["post_datetime"] = pd.to_datetime(d["post_datetime"])
    d["month"] = d["post_datetime"].dt.month_name()
    d["month_num"] = d["post_datetime"].dt.month
    d["weekday"] = d["post_datetime"].dt.day_name()
    d["weekday_num"] = d["post_datetime"].dt.dayofweek
    d["hour"] = d["post_datetime"].dt.hour
    d["hashtag_count"] = d["hashtags"].fillna("").apply(lambda x: len([h for h in str(x).split() if h.startswith("#")]))
    d["total_interactions"] = d["likes"] + d["comments"] + d["shares"]

    weights = {"views": 0.20, "likes": 0.30, "comments": 0.25, "shares": 0.25}
    score = np.zeros(len(d))
    for col, w in weights.items():
        vmin, vmax = d[col].min(), d[col].max()
        norm = (d[col] - vmin) / (vmax - vmin) if vmax > vmin else 0
        score += w * norm
    d["performance_score"] = (score * 100).round(2)
    return d


def render_data_summary(raw):
    section_title("bi-clipboard-data-fill", "Data Summary")
    n_rows, n_cols = raw.shape
    mem_mb = raw.memory_usage(deep=True).sum() / (1024 ** 2)
    dupes = raw.duplicated().sum()

    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi_card("bi-table", "Rows", f"{n_rows:,}", color="#6C5CE7")
    with k2: kpi_card("bi-columns-gap", "Columns", f"{n_cols}", color="#0984E3")
    with k3: kpi_card("bi-hdd-fill", "Memory Usage", f"{mem_mb:.2f} MB", color="#00B894")
    with k4: kpi_card("bi-files", "Duplicate Rows", f"{dupes:,}",
                       sub="⚠️ found" if dupes else "none", color="#FF6B6B" if dupes else "#00B894")

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        section_title("bi-exclamation-triangle-fill", "Missing Values", "#FF6B6B")
        miss = raw.isnull().sum()
        miss_pct = (miss / len(raw) * 100).round(2)
        miss_df = pd.DataFrame({"Column": raw.columns, "Missing": miss.values, "Missing %": miss_pct.values})
        miss_df = miss_df.sort_values("Missing", ascending=False)
        st.dataframe(miss_df, use_container_width=True, hide_index=True, height=280)
    with col2:
        section_title("bi-tags-fill", "Data Types", "#0984E3")
        dtype_df = pd.DataFrame({"Column": raw.columns, "Type": raw.dtypes.astype(str).values})
        st.dataframe(dtype_df, use_container_width=True, hide_index=True, height=280)

    section_title("bi-calculator-fill", "Descriptive Statistics (numeric columns)", "#00B894")
    st.dataframe(raw.describe().T.round(3), use_container_width=True)


# ===========================================================================
# SESSION STATE (no dataset loaded by default)
# ===========================================================================
if "df" not in st.session_state:
    st.session_state.df = None
if "df_history" not in st.session_state:
    st.session_state.df_history = []

# ===========================================================================
# TOP NAVBAR
# ===========================================================================
page = None
col_brand, col_nav = st.columns([0.85, 4.45])
with col_brand:
    st.markdown(
        '<div class="navbar-brand">'
        '<div class="navbar-brand-icon"><i class="bi bi-graph-up-arrow"></i></div>'
        '<div class="navbar-brand-text">Social Pulse</div>'
        '</div>',
        unsafe_allow_html=True,
    )
with col_nav:
    page = option_menu(
        menu_title=None,
        options=["Overview", "Dataset", "Insights", "Predict", "About"],
        icons=["house-fill", "table", "bar-chart-line-fill", "cpu-fill", "info-circle-fill"],
        orientation="horizontal",
        default_index=1 if st.session_state.df is None else 0,
        styles={
            "container": {"padding": "6px 10px", "background-color": "#ffffff",
                           "border-radius": "16px", "box-shadow": "0 2px 10px rgba(20,20,43,0.06)",
                           "margin-bottom": "18px"},
            "icon": {"font-size": "16px"},
            "nav-link": {"font-size": "14.5px", "font-weight": "600", "text-align": "center",
                         "margin": "0 4px", "border-radius": "10px", "padding": "10px 16px",
                         "color": "#5c5c6e"},
            "nav-link-selected": {"background-color": "#6C5CE7", "color": "white"},
        },
    )

raw_df = st.session_state.df
df = engineer_features(raw_df) if raw_df is not None else None

# ===========================================================================
# PAGE: DATASET  (upload + validate + summary + editor)
# ===========================================================================
if page == "Dataset":
    section_title("bi-cloud-upload-fill", "Upload Your Dataset")
    st.caption("Only CSV files matching the social media performance schema are accepted "
               "(platform, content_type, topic, language, region, post_datetime, hashtags, "
               "views, likes, comments, shares, engagement_rate, sentiment_score, is_viral).")

    uploaded = st.file_uploader("Browse files", type=["csv"], label_visibility="collapsed")

    if uploaded is not None:
        try:
            candidate = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"❌ Could not read this file as a CSV: {e}")
            candidate = None
        if candidate is not None:
            is_valid, msg = validate_dataset(candidate)
            if not is_valid:
                st.error(f"❌ {msg}")
            else:
                candidate["post_datetime"] = pd.to_datetime(candidate["post_datetime"])
                st.session_state.df = candidate
                st.session_state.df_history = []
                st.success(f"✅ {msg} Loaded {len(candidate):,} rows.")
                st.rerun()

    if raw_df is None:
        st.write("")
        empty_state("Browse for a CSV above to get started.")
        st.stop()

    st.markdown("---")
    b1, b2 = st.columns([1, 5])
    with b1:
        if st.button("🗑️ Clear Dataset", use_container_width=True):
            st.session_state.df = None
            st.session_state.df_history = []
            st.rerun()

    render_data_summary(raw_df)

    st.markdown("---")
    section_title("bi-pencil-square", "Edit Your Dataset")
    st.caption("Edit cells directly, add or delete rows. Save to apply changes across Insights & Predict.")
    edited_df = st.data_editor(raw_df, num_rows="dynamic", use_container_width=True, height=420, key="data_editor")

    e1, e2, e3 = st.columns(3)
    with e1:
        if st.button("💾 Save Changes", type="primary", use_container_width=True):
            st.session_state.df_history.append(raw_df.copy())
            st.session_state.df = edited_df
            st.success(f"Saved. Dataset now has {len(edited_df)} rows.")
            st.rerun()
    with e2:
        if st.button("↩️ Undo Last Save", use_container_width=True, disabled=len(st.session_state.df_history) == 0):
            st.session_state.df = st.session_state.df_history.pop()
            st.success("Reverted.")
            st.rerun()
    with e3:
        csv_buf = io.StringIO()
        edited_df.to_csv(csv_buf, index=False)
        st.download_button("⬇️ Download CSV", data=csv_buf.getvalue(), file_name="social_media_edited.csv",
                            mime="text/csv", use_container_width=True)

    st.markdown("---")
    section_title("bi-plus-circle-fill", "Add a Post via Form")
    hashtag_lookup = {
        "Sports": "#sports #football #basketball #tennis #cricket #golf #hockey #rugby #f1 #formula1 #motorsports",
        "Education": "#education #learning #school #university #college #schoollife #studentlife #educationlife #learner #learnerlife #learnercommunity",
        "Entertainment": "#entertainment #movies #tv #music #books #games #movies #tv #music #books #games",
        "Lifestyle": "#lifestyle #fashion #beauty #fitness #food #travel #traveling #travelblog #foodie #foodieblog #foodiecommunity #outfit #outfitpost #ootd #ootdpost #fashionpost #fashionblog #fashioncommunity",
        "Politics": "#politics #politician #politicianlife #politiciancommunity #politicianblog #politicianpost #politicianlife #politiciancommunity #politicianblog #politicianpost",
        "Technology": "#technology #tech #technews #techblog #techpost #techlife #techcommunity #techblog #techpost #techlife #techcommunity #AI #machinelearning #artificialintelligence #deeplearning #machinelearningcommunity #artificialintelligencecommunity #deeplearningcommunity",
    }
    # Platform lives OUTSIDE the form on purpose: widgets inside st.form only trigger a
    # rerun on submit, so a platform-dependent dropdown (content_type) would always show
    # stale options from the last full rerun instead of updating live as you pick a platform.
    platform = st.selectbox("Platform", sorted(raw_df["platform"].unique()), key="add_row_platform")
    content_options = PLATFORM_CONTENT_MAP.get(platform, sorted(raw_df["content_type"].unique()))

    with st.form("add_row_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            content_type = st.selectbox("Content Type", content_options)
            topic = st.selectbox("Topic", sorted(raw_df["topic"].unique()))
        with c2:
            language = st.selectbox("Language", sorted(raw_df["language"].unique()))
            region = st.selectbox("Region", sorted(raw_df["region"].unique()))
            post_date = st.date_input("Post Date")
        with c3:
            post_time = st.time_input("Post Time")
            views = st.number_input("Views", min_value=0, value=100000)
            likes = st.number_input("Likes", min_value=0, value=5000)
        c4, c5, c6 = st.columns(3)
        with c4:
            comments = st.number_input("Comments", min_value=0, value=500)
            shares = st.number_input("Shares", min_value=0, value=200)
        with c5:
            engagement_rate = st.number_input("Engagement Rate", min_value=0.0, value=0.05, format="%.4f")
            sentiment_score = st.number_input("Sentiment Score", min_value=-1.0, max_value=1.0, value=0.0, format="%.3f")
        with c6:
            is_viral = st.selectbox("Is Viral?", [0, 1])

        if st.form_submit_button("Add Row", type="primary"):
            new_id = f"SM_{100000 + len(raw_df) + len(st.session_state.df_history) + np.random.randint(1, 9999)}"
            dt = pd.Timestamp.combine(post_date, post_time)
            new_row = pd.DataFrame([{
                "post_id": new_id, "platform": platform, "content_type": content_type,
                "topic": topic, "language": language, "post_datetime": dt,
                "hashtags": hashtag_lookup.get(topic, ""), "views": views, "likes": likes,
                "comments": comments, "shares": shares, "engagement_rate": engagement_rate,
                "sentiment_score": sentiment_score, "is_viral": is_viral, "region": region,
            }])
            st.session_state.df_history.append(raw_df.copy())
            st.session_state.df = pd.concat([raw_df, new_row], ignore_index=True)
            st.success("Row added!")
            st.rerun()

# ===========================================================================
# PAGE: OVERVIEW
# ===========================================================================
elif page == "Overview":
    if df is None:
        empty_state()
        st.stop()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_card("bi-collection-play-fill", "Total Posts", f"{len(df):,}", color="#6C5CE7")
    with c2: kpi_card("bi-fire", "Viral Rate", f"{df['is_viral'].mean()*100:.1f}%", color="#FF6B6B")
    with c3: kpi_card("bi-speedometer2", "Avg Score", f"{df['performance_score'].mean():.1f}/100", color="#00B894")
    with c4: kpi_card("bi-heart-fill", "Avg Engagement", f"{df['engagement_rate'].mean()*100:.2f}%", color="#0984E3")
    with c5: kpi_card("bi-emoji-smile-fill", "Avg Sentiment", f"{df['sentiment_score'].mean():.2f}", color="#FDCB6E")

    st.write("")
    col1, col2 = st.columns([1, 1.4])
    with col1:
        section_title("bi-pie-chart-fill", "Posts by Platform")
        plat_counts = df["platform"].value_counts().reset_index()
        plat_counts.columns = ["platform", "count"]
        fig = px.pie(plat_counts, names="platform", values="count", hole=0.55,
                     color="platform", color_discrete_map=PLATFORM_COLORS)
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        section_title("bi-bar-chart-fill", "Viral Rate by Platform")
        viral_by_plat = df.groupby("platform")["is_viral"].mean().reset_index()
        viral_by_plat["is_viral"] *= 100
        fig = px.bar(viral_by_plat, x="platform", y="is_viral", color="platform",
                     color_discrete_map=PLATFORM_COLORS, labels={"is_viral": "Viral Rate (%)"}, text_auto=".1f")
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig, use_container_width=True)

    section_title("bi-table", "Recent Posts")
    st.dataframe(df.sort_values("post_datetime", ascending=False).head(15)
                 [["post_id", "platform", "content_type", "topic", "region", "views", "likes",
                   "engagement_rate", "performance_score", "is_viral"]],
                 use_container_width=True, hide_index=True)

# ===========================================================================
# PAGE: INSIGHTS (EDA)
# ===========================================================================
elif page == "Insights":
    if df is None:
        empty_state()
        st.stop()

    section_title("bi-funnel-fill", "Filters")
    st.caption("Click to toggle a value on/off. All values are selected by default.")

    st.markdown("**Platform**")
    f_platform = st.pills("Platform", sorted(df["platform"].unique()), selection_mode="multi",
                           default=list(sorted(df["platform"].unique())), label_visibility="collapsed", key="f_platform")
    st.markdown("**Topic**")
    f_topic = st.pills("Topic", sorted(df["topic"].unique()), selection_mode="multi",
                        default=list(sorted(df["topic"].unique())), label_visibility="collapsed", key="f_topic")
    st.markdown("**Region**")
    f_region = st.pills("Region", sorted(df["region"].unique()), selection_mode="multi",
                         default=list(sorted(df["region"].unique())), label_visibility="collapsed", key="f_region")
    st.markdown("**Content Type**")
    f_content = st.pills("Content Type", sorted(df["content_type"].unique()), selection_mode="multi",
                          default=list(sorted(df["content_type"].unique())), label_visibility="collapsed", key="f_content")

    if not f_platform or not f_topic or not f_region or not f_content:
        st.warning("Select at least one value in every filter row to see data.")
        st.stop()

    fdf = df[df["platform"].isin(f_platform) & df["topic"].isin(f_topic) &
             df["region"].isin(f_region) & df["content_type"].isin(f_content)]

    if fdf.empty:
        st.warning("No data matches the selected filters.")
        st.stop()

    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("bi-collection-play-fill", "Posts", f"{len(fdf):,}", color="#6C5CE7")
    with c2: kpi_card("bi-fire", "Viral Rate", f"{fdf['is_viral'].mean()*100:.1f}%", color="#FF6B6B")
    with c3: kpi_card("bi-speedometer2", "Avg Score", f"{fdf['performance_score'].mean():.1f}/100", color="#00B894")
    with c4: kpi_card("bi-emoji-smile-fill", "Avg Sentiment", f"{fdf['sentiment_score'].mean():.2f}", color="#FDCB6E")
    st.write("")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📊 Platform & Topic", "⏰ Best Time to Post", "🏷️ Topic Performance", "🔗 Correlations", "📉 Distributions"]
    )

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            v = fdf.groupby("platform")["is_viral"].mean().reset_index(); v["is_viral"] *= 100
            st.plotly_chart(px.bar(v, x="platform", y="is_viral", color="platform", color_discrete_map=PLATFORM_COLORS,
                                    title="Viral Rate (%) by Platform", labels={"is_viral": "Viral Rate (%)"}),
                             use_container_width=True)
        with col2:
            v = fdf.groupby("content_type")["performance_score"].mean().reset_index()
            st.plotly_chart(px.bar(v, x="content_type", y="performance_score", color="content_type",
                                    title="Avg Performance Score by Content Type"), use_container_width=True)
        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(px.box(fdf, x="platform", y="engagement_rate", color="platform",
                                    color_discrete_map=PLATFORM_COLORS, title="Engagement Rate by Platform"),
                             use_container_width=True)
        with col4:
            r = fdf.groupby("region")["performance_score"].mean().reset_index()
            st.plotly_chart(px.bar(r, x="region", y="performance_score", color="region",
                                    title="Avg Performance Score by Region"), use_container_width=True)
        heat = fdf.groupby(["platform", "topic"])["is_viral"].mean().reset_index()
        heat_pivot = heat.pivot(index="platform", columns="topic", values="is_viral")
        st.plotly_chart(px.imshow(heat_pivot, text_auto=".2f", color_continuous_scale="Purples",
                                   title="Viral Rate: Platform x Topic", aspect="auto"), use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            m = fdf.groupby("month_num").agg(views=("views", "mean"), month=("month", "first")).reset_index().sort_values("month_num")
            st.plotly_chart(px.line(m, x="month", y="views", markers=True, title="Avg Views by Month"),
                             use_container_width=True)
        with col2:
            w = fdf.groupby("weekday")["is_viral"].mean().reindex(WEEKDAY_ORDER).reset_index(); w["is_viral"] *= 100
            st.plotly_chart(px.bar(w, x="weekday", y="is_viral", title="Viral Rate (%) by Weekday",
                                    labels={"is_viral": "Viral Rate (%)"}), use_container_width=True)

        section_title("bi-clock-fill", "Hour x Weekday Heatmap")
        pivot_metric = st.radio("Metric", ["performance_score", "is_viral", "engagement_rate"], horizontal=True, label_visibility="collapsed")
        hm = fdf.groupby(["weekday", "hour"])[pivot_metric].mean().reset_index()
        hm_pivot = hm.pivot(index="weekday", columns="hour", values=pivot_metric).reindex(WEEKDAY_ORDER)
        st.plotly_chart(px.imshow(hm_pivot, color_continuous_scale="Viridis", aspect="auto",
                                   title=f"Avg {pivot_metric} by Hour & Weekday",
                                   labels={"x": "Hour of Day", "y": "Weekday", "color": pivot_metric}),
                         use_container_width=True)
        col5, col6 = st.columns(2)
        with col5:
            hr = fdf.groupby("hour")["performance_score"].mean().reset_index()
            st.plotly_chart(px.line(hr, x="hour", y="performance_score", markers=True,
                                     title="Avg Performance Score by Hour"), use_container_width=True)
        with col6:
            hr_plat = fdf.groupby(["platform", "hour"])["performance_score"].mean().reset_index()
            st.plotly_chart(px.line(hr_plat, x="hour", y="performance_score", color="platform",
                                     color_discrete_map=PLATFORM_COLORS, title="Score by Hour, per Platform"),
                             use_container_width=True)

    with tab3:
        st.info("Hashtags map 1:1 to topic (6 fixed sets), so this shows topic-level performance instead of tag frequency.")
        col1, col2 = st.columns(2)
        with col1:
            t = fdf.groupby("topic")[["views", "likes", "comments", "shares"]].mean().reset_index()
            t_melt = t.melt(id_vars="topic", var_name="metric", value_name="value")
            st.plotly_chart(px.bar(t_melt, x="topic", y="value", color="metric", barmode="group",
                                    title="Avg Raw Metrics by Topic"), use_container_width=True)
        with col2:
            t2 = fdf.groupby("topic")["performance_score"].mean().sort_values(ascending=False).reset_index()
            st.plotly_chart(px.bar(t2, x="topic", y="performance_score", color="topic",
                                    title="Avg Performance Score by Topic"), use_container_width=True)
        t3 = fdf.groupby("topic")["is_viral"].mean().sort_values(ascending=False).reset_index(); t3["is_viral"] *= 100
        st.plotly_chart(px.bar(t3, x="topic", y="is_viral", title="Viral Rate (%) by Topic",
                                labels={"is_viral": "Viral Rate (%)"}), use_container_width=True)

    with tab4:
        num_cols = ["views", "likes", "comments", "shares", "engagement_rate", "sentiment_score",
                    "hashtag_count", "performance_score", "hour", "is_viral"]
        corr = fdf[num_cols].corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                   title="Correlation Matrix"), use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(px.scatter(fdf, x="engagement_rate", y="performance_score", color="is_viral", opacity=0.6,
                                        title="Engagement Rate vs Performance Score"), use_container_width=True)
        with col2:
            st.plotly_chart(px.scatter(fdf, x="sentiment_score", y="performance_score", color="is_viral", opacity=0.6,
                                        title="Sentiment vs Performance Score"), use_container_width=True)

    with tab5:
        metric = st.selectbox("Choose metric", ["views", "likes", "comments", "shares",
                                                  "engagement_rate", "sentiment_score", "performance_score"])
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(px.histogram(fdf, x=metric, color="is_viral", nbins=40, barmode="overlay",
                                          opacity=0.7, title=f"Distribution of {metric} by Virality"),
                             use_container_width=True)
        with col2:
            st.plotly_chart(px.violin(fdf, y=metric, x="platform", color="platform", box=True,
                                       color_discrete_map=PLATFORM_COLORS, title=f"{metric} by Platform"),
                             use_container_width=True)

# ===========================================================================
# PAGE: PREDICT (ML)
# ===========================================================================
elif page == "Predict":
    section_title("bi-cpu-fill", "ML Lab — Performance, Virality & Timing")

    if df is None:
        empty_state()
        st.stop()

    st.caption("Models train on pre-publish features only (platform, content type, topic, language, region, "
               "sentiment, hashtag count, hour, weekday, month) — never on views/likes/comments/shares.")

    # --- Hard leakage guard: post-publication metrics must never enter the feature set. ---
    # performance_score is derived from these same columns, so if any leaked into X the
    # model would effectively be predicting the target from (a transform of) itself.
    LEAKAGE_COLUMNS = {"views", "likes", "comments", "shares", "engagement_rate", "total_interactions"}
    assert not (LEAKAGE_COLUMNS & set(CAT_FEATURES + NUM_FEATURES)), \
        "Leakage check failed: a post-publication metric is present in the model's feature set."

    model_df = df.dropna(subset=CAT_FEATURES + NUM_FEATURES + ["is_viral", "performance_score"]).copy()
    if len(model_df) < 50:
        st.warning("Need at least 50 rows to train reliable models. Add more data in the Dataset tab.")
        st.stop()

    with st.expander("✅ Feature set & leakage check", expanded=False):
        st.markdown(
            f"**Input features ({len(CAT_FEATURES + NUM_FEATURES)})**: "
            + ", ".join(f"`{f}`" for f in CAT_FEATURES + NUM_FEATURES) + "\n\n"
            f"**Target — `performance_score`**: `0.20×views + 0.30×likes + 0.25×comments + 0.25×shares` "
            f"(each min-max normalized to 0–1, then scaled to 0–100). Computed once, consistently, "
            f"every time the dataset changes — not re-derived per model run.\n\n"
            f"**Verified excluded from features**: {', '.join(f'`{c}`' for c in sorted(LEAKAGE_COLUMNS))} "
            f"— these are post-publication outcomes, so none of them are available to the model at prediction time."
        )

    encoders = {}
    X = model_df[CAT_FEATURES + NUM_FEATURES].copy()
    for col in CAT_FEATURES:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
    y_clf = model_df["is_viral"]
    y_reg = model_df["performance_score"]

    # --- Class distribution check (this is *why* the naive model over-predicts "viral") ---
    class_counts = y_clf.value_counts().sort_index()
    class_pct = (class_counts / class_counts.sum() * 100).round(1)
    st.caption(
        f"Class distribution of `is_viral` — Not Viral: {class_counts.get(0,0)} ({class_pct.get(0,0)}%) · "
        f"Viral: {class_counts.get(1,0)} ({class_pct.get(1,0)}%). This imbalance is why an unweighted "
        f"classifier tends to just predict the majority class — handled below with `class_weight='balanced'` "
        f"/ `scale_pos_weight`."
    )

    with st.expander("⚙️ Training Settings", expanded=("clf" not in st.session_state)):
        c1, c2, c3 = st.columns(3)
        test_size = c1.slider("Test set size (%)", 10, 40, 20) / 100
        n_estimators = c2.slider("Number of trees (RF/XGB)", 50, 500, 200, step=50)
        max_depth = c3.slider("Max tree depth", 2, 20, 8)
        select_metric = st.radio("Pick the best classifier by", ["ROC-AUC", "F1-score"], horizontal=True)
        random_seed = 42  # fixed for reproducibility

        if st.button("🚀 Train & Compare Models", type="primary", use_container_width=True):
            with st.spinner("Training Logistic Regression, Decision Tree, Random Forest"
                             + (", XGBoost" if XGBOOST_AVAILABLE else "") + " and comparing..."):
                Xtr, Xte, yctr, ycte, yrtr, yrte = train_test_split(
                    X, y_clf, y_reg, test_size=test_size, random_state=random_seed,
                    stratify=y_clf if y_clf.nunique() > 1 else None,
                )

                # ---------------- CLASSIFIERS ----------------
                pos, neg = (yctr == 1).sum(), (yctr == 0).sum()
                scale_pos_weight = neg / pos if pos > 0 else 1.0

                classifiers = {
                    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_seed),
                    # min_samples_leaf=20 prevents tiny/pure leaves from producing overconfident
                    # 0%/100% predictions — a single-tree model without this can trivially memorize
                    # small subsets of training data and report false certainty.
                    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", max_depth=max_depth,
                                                             min_samples_leaf=20, random_state=random_seed),
                    "Random Forest": RandomForestClassifier(class_weight="balanced", n_estimators=n_estimators,
                                                              max_depth=max_depth, min_samples_leaf=20,
                                                              random_state=random_seed, n_jobs=-1),
                }
                if XGBOOST_AVAILABLE:
                    # min_child_weight is XGBoost's equivalent of min_samples_leaf -- prevents the
                    # same overconfident-tiny-leaf problem seen in unregularized Decision Trees.
                    classifiers["XGBoost"] = XGBClassifier(scale_pos_weight=scale_pos_weight, n_estimators=n_estimators,
                                                             max_depth=max_depth, min_child_weight=20,
                                                             eval_metric="logloss", random_state=random_seed)

                clf_results = {}
                for name, model in classifiers.items():
                    model.fit(Xtr, yctr)
                    pred = model.predict(Xte)
                    proba = model.predict_proba(Xte)[:, 1]
                    clf_results[name] = {
                        "model": model,
                        "accuracy": accuracy_score(ycte, pred),
                        "precision": precision_score(ycte, pred, zero_division=0),
                        "recall": recall_score(ycte, pred, zero_division=0),
                        "f1": f1_score(ycte, pred, zero_division=0),
                        "roc_auc": roc_auc_score(ycte, proba),
                        "y_pred": pred, "y_proba": proba,
                    }

                metric_key = "roc_auc" if select_metric == "ROC-AUC" else "f1"
                best_clf_name = max(clf_results, key=lambda k: clf_results[k][metric_key])
                best_clf_info = clf_results[best_clf_name]

                # ---------------- REGRESSORS ----------------
                # Baseline: MAE if you just guessed the training-set mean for every post.
                # This gives a plain-English yardstick for "is the model actually better than a naive guess?"
                naive_pred = np.full_like(yrte, fill_value=yrtr.mean(), dtype=float)
                baseline_mae = mean_absolute_error(yrte, naive_pred)

                regressors = {
                    "Linear Regression": LinearRegression(),
                    "Random Forest": RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                                             min_samples_leaf=20, random_state=random_seed, n_jobs=-1),
                    "Gradient Boosting": GradientBoostingRegressor(n_estimators=n_estimators, max_depth=min(max_depth, 6),
                                                                    min_samples_leaf=20, random_state=random_seed),
                }
                if XGBOOST_AVAILABLE:
                    regressors["XGBoost"] = XGBRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                                          min_child_weight=20, random_state=random_seed)

                reg_results = {}
                for name, model in regressors.items():
                    model.fit(Xtr, yrtr)
                    pred = model.predict(Xte)
                    reg_results[name] = {
                        "model": model,
                        "mae": mean_absolute_error(yrte, pred),
                        "rmse": mean_squared_error(yrte, pred) ** 0.5,
                        "y_pred": pred,
                    }
                best_reg_name = min(reg_results, key=lambda k: reg_results[k]["mae"])
                best_reg_info = reg_results[best_reg_name]

            st.session_state.update({
                "clf": best_clf_info["model"], "reg": best_reg_info["model"], "encoders": encoders,
                "best_clf_name": best_clf_name, "best_reg_name": best_reg_name,
                "clf_results": clf_results, "reg_results": reg_results,
                "clf_metrics": {"acc": best_clf_info["accuracy"], "y_test": ycte,
                                 "y_pred": best_clf_info["y_pred"], "y_proba": best_clf_info["y_proba"]},
                "reg_metrics": {"mae": best_reg_info["mae"], "rmse": best_reg_info["rmse"],
                                 "baseline_mae": baseline_mae, "y_test": yrte, "y_pred": best_reg_info["y_pred"]},
            })
            st.success(f"Done — best classifier: **{best_clf_name}** ({select_metric}={clf_results[best_clf_name][metric_key]:.3f}), "
                       f"best regressor: **{best_reg_name}** (MAE={best_reg_info['mae']:.2f}, baseline MAE={baseline_mae:.2f})")

    if "clf" not in st.session_state:
        st.info("Open **Training Settings** above and click **Train & Compare Models** to get started.")
        st.stop()

    clf, reg, enc = st.session_state["clf"], st.session_state["reg"], st.session_state["encoders"]
    clf_results = st.session_state["clf_results"]
    reg_results = st.session_state["reg_results"]
    best_clf_name = st.session_state["best_clf_name"]
    best_reg_name = st.session_state["best_reg_name"]

    cm = st.session_state["clf_metrics"]
    rm = st.session_state["reg_metrics"]
    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi_card("bi-trophy-fill", "Best Classifier", best_clf_name, color="#FF6B6B")
    with k2: kpi_card("bi-bullseye", "ROC-AUC", f"{clf_results[best_clf_name]['roc_auc']:.3f}", color="#FF6B6B")
    with k3: kpi_card("bi-trophy-fill", "Best Regressor", best_reg_name, color="#0984E3")
    with k4: kpi_card("bi-rulers", "Regressor MAE", f"{rm['mae']:.2f}", color="#0984E3")
    st.write("")

    tab_clf, tab_reg, tab_time = st.tabs(
        ["🔥 Virality Classifier", "📈 Performance Score", "⏱️ Optimal Posting Time"]
    )

    with tab_clf:
        st.markdown(f"**Best model: {best_clf_name}** (selected automatically)")
        comp_df = pd.DataFrame([
            {"Model": name, "Accuracy": r["accuracy"], "Precision": r["precision"],
             "Recall": r["recall"], "F1": r["f1"], "ROC-AUC": r["roc_auc"]}
            for name, r in clf_results.items()
        ]).sort_values("ROC-AUC", ascending=False)
        st.dataframe(
            comp_df.style.format({"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}",
                                   "F1": "{:.3f}", "ROC-AUC": "{:.3f}"})
                          .highlight_max(subset=["ROC-AUC", "F1"],
                                          props="background-color:#e8e0ff; color:#17171f; font-weight:700;"),
            use_container_width=True, hide_index=True,
        )

        if clf_results[best_clf_name]["roc_auc"] < 0.55:
            st.warning(
                "⚠️ **Model Insight**: The best classifier achieves an ROC-AUC close to 0.5, indicating that "
                "the available pre-publish features have limited ability to distinguish viral from non-viral "
                "content. Additional audience, historical, or behavioral features would be required for "
                "stronger virality prediction."
            )

        col1, col2 = st.columns(2)
        with col1:
            conf = confusion_matrix(cm["y_test"], cm["y_pred"])
            st.plotly_chart(px.imshow(conf, text_auto=True, x=["Not Viral", "Viral"], y=["Not Viral", "Viral"],
                                       color_continuous_scale="Purples", title=f"Confusion Matrix — {best_clf_name}",
                                       labels=dict(x="Predicted", y="Actual")), use_container_width=True)
        with col2:
            fig = go.Figure()
            colors = ["#6C5CE7", "#FF6B6B", "#00B894", "#FDCB6E"]
            for i, (name, r) in enumerate(clf_results.items()):
                fpr, tpr, _ = roc_curve(cm["y_test"], r["y_proba"])
                fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC={r['roc_auc']:.2f})",
                                          line=dict(color=colors[i % 4], width=3 if name == best_clf_name else 1.5)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#ccc"), name="Random (AUC=0.5)"))
            fig.update_layout(title="ROC Curves — All Models", xaxis_title="FPR", yaxis_title="TPR")
            st.plotly_chart(fig, use_container_width=True)

        if hasattr(clf, "feature_importances_"):
            fi = pd.DataFrame({"feature": CAT_FEATURES + NUM_FEATURES, "importance": clf.feature_importances_}).sort_values("importance", ascending=False)
            st.plotly_chart(px.bar(fi, x="importance", y="feature", orientation="h", title=f"Feature Importance — {best_clf_name}",
                                    color_discrete_sequence=["#6C5CE7"]).update_yaxes(autorange="reversed"),
                             use_container_width=True)
        elif hasattr(clf, "coef_"):
            fi = pd.DataFrame({"feature": CAT_FEATURES + NUM_FEATURES, "importance": np.abs(clf.coef_[0])}).sort_values("importance", ascending=False)
            st.plotly_chart(px.bar(fi, x="importance", y="feature", orientation="h", title=f"|Coefficient| — {best_clf_name}",
                                    color_discrete_sequence=["#6C5CE7"]).update_yaxes(autorange="reversed"),
                             use_container_width=True)

    with tab_reg:
        st.markdown(f"**Best model: {best_reg_name}** (selected automatically, lowest MAE)")
        comp_reg_df = pd.DataFrame([
            {"Model": name, "MAE": r["mae"], "RMSE": r["rmse"]}
            for name, r in reg_results.items()
        ]).sort_values("MAE", ascending=True)
        st.dataframe(
            comp_reg_df.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}"})
                              .highlight_min(subset=["MAE"],
                                              props="background-color:#e0f0ff; color:#17171f; font-weight:700;"),
            use_container_width=True, hide_index=True,
        )
        st.caption(f"Baseline (always predicting the average performance score): MAE = {rm['baseline_mae']:.2f}")

        if reg_results[best_reg_name]["mae"] > rm["baseline_mae"] * 0.9:
            st.warning(
                "⚠️ **Model Insight**: The best regressor's MAE is close to the baseline of simply predicting "
                "the average performance score every time, indicating that the available pre-publish features "
                "have limited ability to explain variation in the performance score. Additional audience, "
                "historical, or behavioral features would be required for stronger performance prediction."
            )

        pred_df = pd.DataFrame({"actual": rm["y_test"], "predicted": rm["y_pred"]})
        fig = px.scatter(pred_df, x="actual", y="predicted", opacity=0.5, title=f"Predicted vs Actual — {best_reg_name}",
                          color_discrete_sequence=["#0984E3"])
        fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(dash="dash", color="red"), name="Perfect fit"))
        st.plotly_chart(fig, use_container_width=True)

        if hasattr(reg, "feature_importances_"):
            fi = pd.DataFrame({"feature": CAT_FEATURES + NUM_FEATURES, "importance": reg.feature_importances_}).sort_values("importance", ascending=False)
            st.plotly_chart(px.bar(fi, x="importance", y="feature", orientation="h", title=f"Feature Importance — {best_reg_name}",
                                    color_discrete_sequence=["#0984E3"]).update_yaxes(autorange="reversed"),
                             use_container_width=True)
        elif hasattr(reg, "coef_"):
            fi = pd.DataFrame({"feature": CAT_FEATURES + NUM_FEATURES, "importance": np.abs(reg.coef_)}).sort_values("importance", ascending=False)
            st.plotly_chart(px.bar(fi, x="importance", y="feature", orientation="h", title=f"|Coefficient| — {best_reg_name}",
                                    color_discrete_sequence=["#0984E3"]).update_yaxes(autorange="reversed"),
                             use_container_width=True)

        with st.expander("🧪 Statistical Significance Test (permutation test)", expanded=False):
            st.caption(
                "A weak MAE could in principle just be an unlucky test split. This test checks that "
                "directly: it retrains the same model many times on the same features but with the "
                "target values randomly shuffled each time, building a 'pure chance' baseline. If the "
                "real model's error isn't meaningfully lower than that baseline, the features genuinely "
                "carry no signal — it's not a fluke of one split."
            )
            n_perms = st.slider("Number of shuffles", 50, 300, 150, step=50, key="perm_n")
            if st.button("▶️ Run Significance Test", use_container_width=True):
                with st.spinner(f"Training {n_perms} models on shuffled targets..."):
                    Xtr_p, Xte_p, ytr_p, yte_p = train_test_split(
                        X, y_reg, test_size=test_size, random_state=random_seed,
                    )
                    real_model = type(reg)(**reg.get_params())
                    real_model.fit(Xtr_p, ytr_p)
                    real_mae = mean_absolute_error(yte_p, real_model.predict(Xte_p))

                    rng = np.random.RandomState(random_seed)
                    null_maes = []
                    for i in range(n_perms):
                        y_shuffled = ytr_p.sample(frac=1, random_state=rng.randint(0, 1_000_000)).reset_index(drop=True)
                        y_shuffled.index = ytr_p.index
                        null_model = type(reg)(**reg.get_params())
                        null_model.fit(Xtr_p, y_shuffled)
                        null_maes.append(mean_absolute_error(yte_p, null_model.predict(Xte_p)))
                    null_maes = np.array(null_maes)
                    # Lower MAE = better, so the real model is only "significant" if it beats
                    # (is lower than) most of the noise-trained models.
                    p_value = (null_maes <= real_mae).mean()

                st.session_state["perm_test"] = {"real_mae": real_mae, "null_maes": null_maes, "p_value": p_value}

            if "perm_test" in st.session_state:
                pt = st.session_state["perm_test"]
                cc1, cc2, cc3 = st.columns(3)
                with cc1: kpi_card("bi-rulers", "Real Model MAE", f"{pt['real_mae']:.2f}", color="#0984E3")
                with cc2: kpi_card("bi-shuffle", "Null Mean MAE (shuffled)", f"{pt['null_maes'].mean():.2f}", color="#a3a3af")
                with cc3: kpi_card("bi-clipboard-check", "p-value", f"{pt['p_value']:.3f}", color="#FF6B6B" if pt["p_value"] > 0.05 else "#00B894")

                fig = px.histogram(pt["null_maes"], nbins=30, title="Null Distribution (shuffled-target MAE) vs Real Model",
                                    labels={"value": "MAE"}, color_discrete_sequence=["#a3a3af"])
                fig.add_vline(x=pt["real_mae"], line_dash="dash", line_color="#FF6B6B",
                               annotation_text="Real model MAE", annotation_position="top")
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                if pt["p_value"] > 0.05:
                    st.warning(
                        f"⚠️ **Not statistically significant** (p={pt['p_value']:.3f} > 0.05). The real model's error "
                        f"falls within the range you'd expect from a model trained on pure noise. This formally "
                        f"confirms — rather than just suggests — that the current features don't carry real "
                        f"predictive signal for performance score in this dataset."
                    )
                else:
                    st.success(
                        f"✅ Statistically significant (p={pt['p_value']:.3f} < 0.05). The real model performs "
                        f"meaningfully better than chance."
                    )


        st.markdown("---")
        section_title("bi-magic", "Predict a New Post")
        with st.form("score_predict_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                p_platform = st.selectbox("Platform", sorted(raw_df["platform"].unique()))
                content_options = PLATFORM_CONTENT_MAP.get(p_platform, sorted(raw_df["content_type"].unique()))
                p_content = st.selectbox("Content Type", content_options)
            with c2:
                p_topic = st.selectbox("Topic", sorted(raw_df["topic"].unique()))
                p_language = st.selectbox("Language", sorted(raw_df["language"].unique()))
            with c3:
                p_region = st.selectbox("Region", sorted(raw_df["region"].unique()))
                p_weekday = st.selectbox("Day of Week", WEEKDAY_ORDER)
            c4, c5, c6 = st.columns(3)
            with c4: p_hour = st.slider("Hour of Day", 0, 23, 12)
            with c5: p_sentiment = st.slider("Sentiment Score", -1.0, 1.0, 0.0)
            with c6: p_hashtag_count = st.slider("Hashtag Count", 0, 25, 8)
            p_month = st.selectbox("Month", MONTH_ORDER)

            if st.form_submit_button("🔮 Predict", type="primary"):
                row = {"platform": p_platform, "content_type": p_content, "topic": p_topic,
                       "language": p_language, "region": p_region, "sentiment_score": p_sentiment,
                       "hashtag_count": p_hashtag_count, "hour": p_hour,
                       "weekday_num": WEEKDAY_ORDER.index(p_weekday), "month_num": MONTH_ORDER.index(p_month) + 1}
                input_df = pd.DataFrame([row])
                for col in CAT_FEATURES:
                    known = set(enc[col].classes_)
                    val = row[col] if row[col] in known else enc[col].classes_[0]
                    input_df[col] = enc[col].transform([val])
                input_df = input_df[CAT_FEATURES + NUM_FEATURES]
                score_pred = reg.predict(input_df)[0]
                viral_proba = clf.predict_proba(input_df)[0][1]
                cc1, cc2 = st.columns(2)
                with cc1: kpi_card("bi-speedometer2", "Predicted Score", f"{score_pred:.1f}/100", color="#00B894")
                with cc2: kpi_card("bi-fire", "Viral Probability", f"{viral_proba*100:.1f}%", color="#FF6B6B")
                st.progress(min(max(score_pred / 100, 0.0), 1.0))
                if viral_proba > 0.95 or viral_proba < 0.05:
                    st.caption(
                        "⚠️ This probability is close to 0% or 100% — given the weak/no signal found in the "
                        "Model Comparison and Significance Test above, treat an extreme reading like this with "
                        "skepticism rather than as genuine certainty."
                    )

    with tab_time:
        st.caption("Sweeps every hour×weekday combination for a chosen platform/content type/topic, "
                   "ranking by predicted score × viral probability.")
        c1, c2, c3 = st.columns(3)
        with c1:
            r_platform = st.selectbox("Platform", sorted(raw_df["platform"].unique()), key="rec_platform")
            content_options = PLATFORM_CONTENT_MAP.get(r_platform, sorted(raw_df["content_type"].unique()))
            r_content = st.selectbox("Content Type", content_options, key="rec_content")
        with c2:
            r_topic = st.selectbox("Topic", sorted(raw_df["topic"].unique()), key="rec_topic")
            r_language = st.selectbox("Language", sorted(raw_df["language"].unique()), key="rec_language")
        with c3:
            r_region = st.selectbox("Region", sorted(raw_df["region"].unique()), key="rec_region")
            r_sentiment = st.slider("Assumed Sentiment", -1.0, 1.0, 0.3, key="rec_sentiment")
        r_hashtag_count = st.slider("Assumed Hashtag Count", 0, 25, 8, key="rec_hashtags")

        if st.button("🔎 Find Optimal Posting Windows", type="primary"):
            grid = pd.DataFrame(list(product(range(24), range(7))), columns=["hour", "weekday_num"])
            grid["platform"] = r_platform; grid["content_type"] = r_content; grid["topic"] = r_topic
            grid["language"] = r_language; grid["region"] = r_region
            grid["sentiment_score"] = r_sentiment; grid["hashtag_count"] = r_hashtag_count
            grid["month_num"] = pd.Timestamp.now().month

            enc_grid = grid.copy()
            for col in CAT_FEATURES:
                known = set(enc[col].classes_)
                val = grid[col].iloc[0] if grid[col].iloc[0] in known else enc[col].classes_[0]
                enc_grid[col] = enc[col].transform([val] * len(grid))
            enc_grid = enc_grid[CAT_FEATURES + NUM_FEATURES]

            grid["predicted_score"] = reg.predict(enc_grid)
            grid["viral_probability"] = clf.predict_proba(enc_grid)[:, 1]
            grid["combined_rank_score"] = grid["predicted_score"] * grid["viral_probability"]
            grid["weekday"] = grid["weekday_num"].apply(lambda i: WEEKDAY_ORDER[i])

            section_title("bi-trophy-fill", "Top 10 Recommended Windows", "#FDCB6E")
            top10 = grid.sort_values("combined_rank_score", ascending=False).head(10)
            display_top = top10[["weekday", "hour", "predicted_score", "viral_probability", "combined_rank_score"]].copy()
            display_top["viral_probability"] = (display_top["viral_probability"] * 100).round(1).astype(str) + "%"
            display_top["predicted_score"] = display_top["predicted_score"].round(1)
            display_top["combined_rank_score"] = display_top["combined_rank_score"].round(1)
            display_top.columns = ["Weekday", "Hour", "Predicted Score", "Viral Probability", "Combined Rank"]
            st.dataframe(display_top, use_container_width=True, hide_index=True)

            best = top10.iloc[0]
            st.success(f"🎯 Best window: **{best['weekday']} at {int(best['hour']):02d}:00** — "
                       f"predicted score {best['predicted_score']:.1f}/100, "
                       f"{best['viral_probability']*100:.1f}% chance of going viral.")

            heat_pivot = grid.pivot(index="weekday", columns="hour", values="combined_rank_score").reindex(WEEKDAY_ORDER)
            st.plotly_chart(px.imshow(heat_pivot, color_continuous_scale="Viridis", aspect="auto",
                                       title=f"Combined Rank Score — {r_platform} / {r_content} / {r_topic}",
                                       labels={"x": "Hour of Day", "y": "Weekday", "color": "Score"}),
                             use_container_width=True)
        else:
            st.info("Set your options above and click **Find Optimal Posting Windows**.")

# ===========================================================================
# PAGE: ABOUT
# ===========================================================================
elif page == "About":
    section_title("bi-info-circle-fill", "About This Project")
    st.caption("A Data Science & Machine Learning dashboard for analyzing social media performance, predicting content virality and performance, and finding optimal posting windows.")

    st.write("")
    section_title("bi-stack", "Tech Stack")
    st.markdown(
        "**Frontend**: Streamlit, custom CSS theming &nbsp;·&nbsp; "
        "**Data**: pandas, numpy &nbsp;·&nbsp; **Viz**: Plotly &nbsp;·&nbsp; "
        "**ML**: scikit-learn (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) + XGBoost"
    )

    st.write("")
    section_title("bi-diagram-3-fill", "How It's Built")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**Data pipeline**
- Upload-only ingestion — no bundled default dataset
- Schema validation rejects files missing required columns before anything loads
- Automatic profiling report on successful upload (memory, missing values, duplicates, dtypes, descriptive stats)
- Inline editing with save/undo history
        """)
    with c2:
        st.markdown("""
**ML pipeline**
- Features are strictly pre-publish (platform, content type, topic, language, region, sentiment,
  hashtag count, hour, weekday, month) — enforced by a hard runtime assertion, never the engagement
  metrics being predicted, to avoid leakage
- **Virality**: 4 classifiers trained and compared (Logistic Regression, Decision Tree, Random Forest,
  XGBoost), each with class-imbalance handling (`class_weight="balanced"` / `scale_pos_weight`) since
  ~70% of posts are labeled viral. Evaluated on Accuracy, Precision, Recall, F1, and ROC-AUC — not
  accuracy alone. Best model auto-selected by your choice of ROC-AUC or F1
- **Performance Score**: 4 regressors compared (Linear Regression, Random Forest, Gradient Boosting,
  XGBoost), evaluated on MAE/RMSE against a naive "always predict the average" baseline. Best model
  auto-selected by lowest MAE
- Tree-based models are leaf-regularized (`min_samples_leaf` / `min_child_weight`) to stop them from
  making overconfident 0%/100% predictions off tiny, coincidental slivers of training data
- A permutation significance test retrains the winning model on randomly shuffled targets to check
  whether its error is *statistically* better than chance, not just numerically lower
- An optimal-posting-time recommender sweeps every hour×weekday combination through the selected classification and regression models.
        """)

    st.write("")
    section_title("bi-exclamation-triangle-fill", "Design Decisions & Limitations", "#FF6B6B")
    st.markdown("""
- **Performance Score** is an engineered target (no ground-truth "performance" column exists in typical
  social datasets), built as a transparent weighted composite of views/likes/comments/shares rather than
  an opaque black box.
- **No data leakage**: models only ever see information known before a post goes live — never the
  engagement numbers they're predicting. This is verified by a hard assertion, not just documented.
- **The honest result, formally tested rather than assumed**: a permutation significance test shows the
  best regressor's error is not statistically distinguishable from a model trained on randomly shuffled
  targets (p ≈ 0.26–0.35 depending on run). The available pre-publish features do not provide strong predictive signal for performance score in this dataset, while virality prediction also shows limited discriminatory power. Richer data (audience size, historical performance, actual content) would likely be needed for substantially stronger predictions.
    """)


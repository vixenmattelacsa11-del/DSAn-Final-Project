import json
import os
import re
import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(
    page_title="Trentino · Winter Stay Policy",
    page_icon="🏔️",
    layout="wide",
)

ART = "artifacts"
LISTINGS_CANDIDATES = ["listings.csv", os.path.join(ART, "listings.csv")]
ACCENT_TEAL = "#2DD4BF"
ACCENT_RED = "#F43F5E"
ACCENT_GREEN = "#22C55E"
ACCENT_BAR = "#38BDF8"

TRENTINO_PLACES = [
    ("Trento", 46.07, 11.12),
    ("Rovereto", 45.89, 11.04),
    ("Riva del Garda", 45.89, 10.84),
    ("Arco", 45.92, 10.89),
    ("Ledro", 45.88, 10.76),
    ("Madonna di Campiglio", 46.23, 10.83),
    ("Pinzolo / Val Rendena", 46.16, 10.76),
    ("Andalo / Paganella", 46.17, 11.00),
    ("Molveno", 46.14, 10.97),
    ("Cles / Val di Non", 46.36, 11.03),
    ("Malé / Val di Sole", 46.35, 10.91),
    ("Folgarida / Dimaro", 46.32, 10.87),
    ("Passo del Tonale", 46.26, 10.58),
    ("Peio", 46.36, 10.67),
    ("Cavalese / Val di Fiemme", 46.29, 11.46),
    ("Predazzo", 46.31, 11.60),
    ("Moena", 46.38, 11.66),
    ("Canazei / Val di Fassa", 46.48, 11.77),
    ("San Martino di Castrozza", 46.26, 11.80),
    ("Fiera di Primiero", 46.18, 11.83),
    ("Borgo Valsugana", 46.05, 11.46),
    ("Levico Terme", 46.01, 11.30),
    ("Pergine Valsugana", 46.06, 11.24),
    ("Folgaria / Alpe Cimbra", 45.92, 11.18),
    ("Lavarone", 45.93, 11.27),
    ("Comano Terme", 46.03, 10.87),
    ("Tione di Trento", 46.04, 10.73),
    ("Storo / Valle del Chiese", 45.85, 10.58),
    ("Ala / Vallagarina", 45.76, 11.00),
    ("Baselga di Piné", 46.13, 11.24),
]

AMENITY_KEYWORDS = {
    "kitchen": ["kitchen"],
    "wifi": ["wifi"],
    "heating": ["heating"],
    "fireplace": ["fireplace"],
    "parking": ["parking"],
    "ski in out": ["ski-in", "ski in"],
    "mountain view": ["mountain view"],
    "balcony": ["balcony"],
    "sauna": ["sauna"],
    "pool": ["pool"],
    "washer": ["washer"],
    "dishwasher": ["dishwasher"],
    "pets allowed": ["pets allowed"],
    "elevator": ["elevator"],
}


def format_area_label(code):
    s = str(code).strip()
    if "_" not in s:
        return s
    parts = s.split("_", 1)
    try:
        lat = int(parts[0]) / 10.0 + 0.05
        lon = int(parts[1]) / 10.0 + 0.05
    except ValueError:
        return s
    best_name, best_dist = s, float("inf")
    for name, plat, plon in TRENTINO_PLACES:
        d = (lat - plat) ** 2 + (lon - plon) ** 2
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


def latlon_to_cell(lat, lon):
    try:
        return f"{int(np.floor(float(lat) * 10))}_{int(np.floor(float(lon) * 10))}"
    except (TypeError, ValueError):
        return "460_111"


def parse_baths_int(text):
    if pd.isna(text):
        return 1
    t = str(text).lower()
    if "half" in t:
        return 1
    m = re.search(r"(\d+(\.\d+)?)", t)
    return max(1, int(round(float(m.group(1))))) if m else 1


def parse_amenities_raw(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, list):
        items = raw
    else:
        try:
            items = json.loads(raw)
        except Exception:
            items = [x.strip() for x in str(raw).strip("[]").split(",") if x.strip()]
    return [str(a) for a in items if str(a) != "Long term stays allowed"]


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def section(title, subtitle=None):
    st.markdown(f'<div class="sec-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="sec-sub">{subtitle}</div>', unsafe_allow_html=True)


def kpi(label, value, sub=None):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        '<div class="kpi">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f"{sub_html}"
        "</div>"
    )


def chart_card(title, subtitle, chart):
    with st.container(border=True):
        st.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card-sub">{subtitle}</div>', unsafe_allow_html=True)
        st.altair_chart(chart, use_container_width=True)


def style_chart(chart):
    return (
        chart.properties(height=275)
        .configure_view(stroke=None, fill="#0F172A")
        .configure_axis(
            labelColor="#CBD5E1",
            titleColor="#94A3B8",
            gridColor="#1E293B",
            domainColor="#334155",
            tickColor="#334155",
            labelLimit=220,
        )
    )


def bar_h(series, color=ACCENT_TEAL, pct=True):
    s = pd.Series(series).dropna()
    if s.empty:
        s = pd.Series({"No data": 0.0})
    df_c = pd.DataFrame({
        "label": s.index.astype(str),
        "val": pd.to_numeric(s.values, errors="coerce"),
    }).fillna(0.0)
    fmt = ".0%" if pct else ",.0f"
    return style_chart(
        alt.Chart(df_c)
        .mark_bar(color=color, cornerRadiusEnd=6)
        .encode(
            y=alt.Y("label:N", sort="-x", title=None),
            x=alt.X("val:Q", title=None, axis=alt.Axis(format=fmt)),
            tooltip=[
                alt.Tooltip("label:N", title="Area"),
                alt.Tooltip("val:Q", title="Stricter Share", format=fmt),
            ],
        )
    )


def bar_v(series, color=ACCENT_BAR, pct=True):
    s = pd.Series(series).dropna()
    if s.empty:
        s = pd.Series({"No data": 0.0})
    df_c = pd.DataFrame({
        "label": s.index.astype(str),
        "val": pd.to_numeric(s.values, errors="coerce"),
    }).fillna(0.0)
    fmt = ".0%" if pct else ",.0f"
    return style_chart(
        alt.Chart(df_c)
        .mark_bar(color=color, cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("label:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("val:Q", title=None, axis=alt.Axis(format=fmt)),
            tooltip=[
                alt.Tooltip("label:N", title="Category"),
                alt.Tooltip("val:Q", title="Value", format=fmt),
            ],
        )
    )


def unwrap_estimator(obj):
    if isinstance(obj, dict) and "pipe" in obj:
        return obj["pipe"], obj.get("threshold"), obj.get("features"), obj.get("name")
    return obj, None, None, None


def get_expected_cols(est, fallback_cols, explicit_features=None):
    if explicit_features:
        return list(explicit_features)
    if hasattr(est, "feature_names_in_"):
        return list(est.feature_names_in_)
    if hasattr(est, "named_steps") and "prep" in est.named_steps:
        prep = est.named_steps["prep"]
        if hasattr(prep, "transformers_"):
            extracted = []
            for _, _, c_list in prep.transformers_:
                if isinstance(c_list, (list, tuple, pd.Index)):
                    extracted.extend(list(c_list))
            if extracted:
                return list(dict.fromkeys(extracted))
    return list(dict.fromkeys(fallback_cols))


def build_aligned_df(records, est, cat_cols, num_cols, explicit_features=None):
    cols = get_expected_cols(est, cat_cols + num_cols, explicit_features=explicit_features)
    cat_set = set(cat_cols) | {"room_type", "property_type", "area_cell", "neighbourhood_cleansed"}
    out = pd.DataFrame(index=range(len(records)), columns=cols)
    for c in cols:
        col_vals = []
        for rec in records:
            if c in rec and rec[c] is not None:
                col_vals.append(rec[c])
            elif c == "host_years" and "host_tenure_years" in rec:
                col_vals.append(rec["host_tenure_years"])
            elif c == "host_tenure_years" and "host_years" in rec:
                col_vals.append(rec["host_years"])
            elif c == "amenity_count" and "n_amenities" in rec:
                col_vals.append(rec["n_amenities"])
            elif c == "n_amenities" and "amenity_count" in rec:
                col_vals.append(rec["amenity_count"])
            elif c == "area_cell" and "neighbourhood_cleansed" in rec:
                col_vals.append(rec["neighbourhood_cleansed"])
            elif c == "neighbourhood_cleansed" and "area_cell" in rec:
                col_vals.append(rec["area_cell"])
            elif c.startswith("am_") and ("amen_" + c[3:]) in rec:
                col_vals.append(rec["amen_" + c[3:]])
            elif c.startswith("amen_") and ("am_" + c[5:]) in rec:
                col_vals.append(rec["am_" + c[5:]])
            elif c in cat_set:
                col_vals.append("Entire rental unit" if c == "property_type" else "")
            else:
                col_vals.append(0.0)
        if c in cat_set:
            out[c] = pd.Series(col_vals, dtype=object).fillna("").astype(str)
        else:
            out[c] = pd.to_numeric(pd.Series(col_vals), errors="coerce").fillna(0.0)
    return out[cols]


st.markdown("""
<style>
  .stApp {
    background: radial-gradient(circle at top right, #131C31 0%, #090D16 55%, #070A11 100%);
    color: #F1F5F9;
  }
  section[data-testid="stSidebar"] {
    background: #0D121D;
    border-right: 1px solid #1E293B;
  }
  .sb-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.7rem;
    border-radius: 999px;
    background: rgba(244, 63, 94, 0.14);
    border: 1px solid rgba(244, 63, 94, 0.35);
    color: #FDA4AF;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 0.65rem;
  }
  .sb-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #F43F5E;
  }
  .sb-user {
    font-size: 0.92rem;
    color: #E2E8F0;
    margin-bottom: 0.75rem;
  }
  .hero {
    padding: 1.35rem 1.6rem;
    border-radius: 14px;
    background: linear-gradient(120deg, rgba(17, 24, 39, 0.96) 0%, rgba(24, 34, 56, 0.92) 100%);
    border: 1px solid #24324A;
    border-left: 4px solid #F43F5E;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    margin-bottom: 1.15rem;
  }
  .hero-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38BDF8;
    margin-bottom: 0.3rem;
  }
  .hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.75rem;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.02em;
  }
  .hero p {
    margin: 0;
    color: #94A3B8;
    font-size: 0.94rem;
    line-height: 1.45;
  }
  .sec-title {
    font-size: 1.18rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 0.4rem;
    margin-bottom: 0.15rem;
  }
  .sec-sub {
    font-size: 0.86rem;
    color: #94A3B8;
    margin-bottom: 0.75rem;
  }
  .card-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.15rem;
  }
  .card-sub {
    font-size: 0.8rem;
    color: #94A3B8;
    margin-bottom: 0.55rem;
  }
  .ctitle {
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: 0.01em;
    margin-bottom: 0.65rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid #1E293B;
    color: #38BDF8;
  }
  .kpi {
    padding: 1rem 1.15rem;
    border-radius: 12px;
    border: 1px solid #223047;
    background: linear-gradient(180deg, #111827 0%, #0D1320 100%);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.25);
    margin-bottom: 0.75rem;
  }
  .kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94A3B8;
    font-weight: 600;
  }
  .kpi-val {
    font-size: 1.75rem;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.2;
    margin-top: 0.2rem;
  }
  .kpi-sub {
    font-size: 0.78rem;
    color: #2DD4BF;
    margin-top: 0.25rem;
  }
  .result {
    padding: 1.25rem 1.4rem;
    border-radius: 14px;
    border: 1px solid #26354D;
    background: linear-gradient(180deg, #111827 0%, #0D1320 100%);
  }
  .tag {
    display: inline-block;
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    color: #FFFFFF;
    background: var(--c);
  }
  .big {
    font-size: 2.35rem;
    font-weight: 800;
    color: var(--c);
    margin-top: 0.55rem;
    line-height: 1.1;
  }
  .sub {color: #94A3B8; font-size: 0.9rem; margin-top: 0.15rem;}
  .bar {
    position: relative;
    height: 11px;
    background: #1E293B;
    border-radius: 999px;
    margin: 0.9rem 0 0.4rem 0;
    overflow: visible;
  }
  .fill {height: 100%; background: var(--c); border-radius: 999px;}
  .thr {position: absolute; top: -4px; width: 2px; height: 19px; background: #F8FAFC;}
  .legend {display: flex; justify-content: space-between; font-size: 0.75rem; color: #94A3B8;}
  .note {
    padding: 0.9rem 1.1rem;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px dashed #334155;
    color: #CBD5E1;
    font-size: 0.9rem;
    margin-top: 0.75rem;
  }
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15, 23, 42, 0.78);
    border-color: #223047 !important;
    border-radius: 14px !important;
  }
  button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #F43F5E 0%, #E11D48 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    padding: 0.55rem 1.4rem !important;
    border-radius: 10px !important;
    box-shadow: 0 6px 18px rgba(244, 63, 94, 0.35) !important;
  }
  button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, #FB7185 0%, #E11D48 100%) !important;
  }
  .stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid #1E293B;
  }
  .stTabs [data-baseweb="tab"] {
    color: #94A3B8;
    font-weight: 600;
    padding: 0.55rem 1rem;
  }
  .stTabs [aria-selected="true"] {
    color: #F8FAFC !important;
  }
</style>
""", unsafe_allow_html=True)

# ---------------- admin login gate ----------------
auth_cfg = {}
try:
    if "auth" in st.secrets:
        auth_cfg = dict(st.secrets["auth"])
except Exception:
    auth_cfg = {}

admin_user = str(auth_cfg.get("username", "wengweng"))
admin_pass = str(auth_cfg.get("password", "wengmo"))

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.markdown(
        """
        <div class="hero" style="max-width: 560px; margin: 2.5rem auto 1rem auto;">
          <div class="hero-kicker">Admin Console</div>
          <h1>Trentino Winter Stay Policy</h1>
          <p>Sign in with your administrator credentials to access policy analytics and run listing predictions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 1.15, 1])
    with mid:
        with st.container(border=True):
            u_in = st.text_input("Username", key="login_user", placeholder="Enter admin username")
            p_in = st.text_input("Password", type="password", key="login_pass", placeholder="Enter password")
            st.write("")
            if st.button("Log in", type="primary", use_container_width=True):
                if u_in == admin_user and p_in == admin_pass:
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
    st.stop()

with st.sidebar:
    st.markdown(
        f"""
        <div class="sb-badge"><span class="sb-dot"></span>ADMIN SESSION</div>
        <div class="sb-user">Signed in as <strong>{admin_user}</strong></div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Log out", use_container_width=True):
        st.session_state.authenticated = False
        st.rerun()

NEEDED = ["clf_winter_restrictive.joblib", "reg_price.joblib", "meta.json"]
missing = [f for f in NEEDED if not os.path.exists(os.path.join(ART, f))]
if missing:
    st.error(f"Missing in {ART}: {', '.join(missing)}. Run the notebook first to generate artifacts.")
    st.stop()


@st.cache_resource
def load_bundle():
    with open(os.path.join(ART, "meta.json"), encoding="utf-8") as f:
        meta_obj = json.load(f)
    return (
        joblib.load(os.path.join(ART, "clf_winter_restrictive.joblib")),
        joblib.load(os.path.join(ART, "reg_price.joblib")),
        meta_obj,
    )


@st.cache_data
def load_listings_csv():
    for path in LISTINGS_CANDIDATES:
        if os.path.exists(path):
            df_l = pd.read_csv(path, low_memory=False)
            if "latitude" in df_l.columns and "longitude" in df_l.columns:
                df_l["area_cell"] = [
                    latlon_to_cell(lat, lon) for lat, lon in zip(df_l["latitude"], df_l["longitude"])
                ]
            return df_l
    return None


@st.cache_data
def load_matrix_data():
    pq_path = os.path.join(ART, "training_matrix.parquet")
    csv_path = os.path.join(ART, "training_matrix.csv")
    if os.path.exists(pq_path):
        return pd.read_parquet(pq_path)
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


clf_raw, reg_raw, meta = load_bundle()
clf, clf_thr_saved, clf_feats, clf_name_saved = unwrap_estimator(clf_raw)
reg, _, reg_feats, reg_name_saved = unwrap_estimator(reg_raw)

df_listings = load_listings_csv()
df_mat = load_matrix_data()

if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
    st.error(
        f"Saved models use scikit-learn {meta['sklearn_version']}, while this app runs {sklearn.__version__}. "
        "Re-run the notebook in this environment to refresh artifacts."
    )
    st.stop()

D = dict(meta.get("dashboard") or {})
R = dict(meta.get("ranges") or {})
O = dict(meta.get("options") or {})

src_df = df_mat if (df_mat is not None and len(df_mat) > 0) else df_listings
model_area_col = "area_cell"

for col, fallback_vals in [
    (model_area_col, ["460_111", "459_108", "462_108", "464_111"]),
    ("room_type", ["Entire home/apt", "Private room", "Shared room", "Hotel room"]),
    ("property_type", ["Entire rental unit", "Entire condo", "Private room in home", "Bed and breakfast"]),
]:
    vals = O.get(col)
    if not vals and src_df is not None and col in src_df.columns and src_df[col].notna().any():
        vals = sorted(src_df[col].dropna().astype(str).unique().tolist())
    O[col] = vals if vals else fallback_vals

for r_key, (col_name, lo_def, hi_def) in {
    "accommodates": ("accommodates", 1, 16),
    "bedrooms": ("bedrooms", 0, 10),
    "bathrooms": ("bathrooms", 1, 10),
    "tenure": ("host_years", 0.0, 20.0),
    "n_amenities": ("amenity_count", 0, 100),
}.items():
    cur = R.get(r_key)
    if not isinstance(cur, (list, tuple)) or len(cur) < 2:
        alt_map = {
            "host_years": "hosts_time_as_host_years" if (df_listings is not None and "hosts_time_as_host_years" in df_listings.columns) else "host_tenure_years",
            "amenity_count": "n_amenities",
        }
        use_col = col_name if (src_df is not None and col_name in src_df.columns) else alt_map.get(col_name, col_name)
        if src_df is not None and use_col in src_df.columns and src_df[use_col].notna().any():
            s = pd.to_numeric(src_df[use_col], errors="coerce").dropna()
            if not s.empty:
                lo_v, hi_v = s.min().item(), s.max().item()
                if lo_v == hi_v:
                    hi_v = lo_v + (1 if isinstance(lo_def, int) else 1.0)
                R[r_key] = [lo_v, hi_v]
                continue
        R[r_key] = [lo_def, hi_def]

cat_cols = meta.get("cat_features") or ["room_type", "property_type", "area_cell"]
num_cols = meta.get("num_features") or [
    "latitude", "longitude", "accommodates", "bedrooms", "beds", "bathrooms", "bath_shared", "host_years", "amenity_count"
]

restrictive_col = None
if df_mat is not None:
    restrictive_col = next(
        (c for c in ["y_winter_restrictive", "winter_restrictive", "is_winter_restrictive", "restrictive", "target", "y"] if c in df_mat.columns),
        None,
    )

if df_mat is not None and len(df_mat) > 0:
    y_series = (
        pd.to_numeric(df_mat[restrictive_col], errors="coerce")
        if restrictive_col
        else pd.Series(clf.predict(build_aligned_df(df_mat.to_dict(orient="records"), clf, cat_cols, num_cols, clf_feats)), index=df_mat.index)
    )
    D.setdefault("n_listings", int(len(df_mat)))
    D.setdefault("share_restrictive", float(y_series.mean()))
    if "area_cell" in df_mat.columns:
        area_labels_col = df_mat["area_cell"].astype(str).map(format_area_label)
        D["by_area"] = y_series.groupby(area_labels_col).mean().sort_values(ascending=False).to_dict()
    if "room_type" in df_mat.columns:
        D.setdefault("by_room", y_series.groupby(df_mat["room_type"].astype(str)).mean().sort_values(ascending=False).to_dict())
    if "accommodates" in df_mat.columns:
        D.setdefault(
            "by_capacity",
            {
                str(int(k)): float(v)
                for k, v in y_series.groupby(pd.to_numeric(df_mat["accommodates"], errors="coerce")).mean().dropna().sort_index().items()
            },
        )
    if "winter_gap_hist" not in D:
        gap_col = next((c for c in ["winter_gap", "min_nights_winter_gap", "winter_min_nights_diff"] if c in df_mat.columns), None)
        if gap_col:
            bins = list(range(-5, 11))
            clipped = pd.to_numeric(df_mat[gap_col], errors="coerce").dropna().clip(-5, 10)
            D["winter_gap_hist"] = [int((clipped == b).sum()) for b in bins]
            D["winter_gap_labels"] = [str(b) for b in bins]

if df_listings is not None and len(df_listings) > 0:
    D.setdefault("n_listings", int(len(df_listings)))

D.setdefault("n_listings", 0)
D.setdefault("share_restrictive", 0.0)
D.setdefault("by_area", {})
D.setdefault("by_room", {})
D.setdefault("by_capacity", {"2": 0.0})
D.setdefault("winter_gap_hist", [0])

if clf_thr_saved is not None:
    meta.setdefault("threshold", float(clf_thr_saved))
meta.setdefault("threshold", 0.5)

if not isinstance(meta.get("defaults"), dict):
    meta["defaults"] = {"n_amenities": 10}
meta["defaults"].setdefault("n_amenities", 10)
if not meta.get("key_amenities"):
    amen_cols = [c for c in (df_mat.columns if df_mat is not None else []) if c.startswith(("am_", "amen_"))]
    if amen_cols:
        meta["key_amenities"] = [c.split("_", 1)[1].replace("_", " ") for c in amen_cols]
    else:
        meta["key_amenities"] = list(AMENITY_KEYWORDS.keys())

meta.setdefault("clf_model", clf_name_saved or type(clf).__name__)
meta.setdefault("reg_model", reg_name_saved or type(reg).__name__)

st.markdown("""
<div class="hero">
  <div class="hero-kicker">Trentino · Winter Analytics</div>
  <h1>Trentino Winter Stay Policy</h1>
  <p>Predict whether a listing applies a stricter winter minimum stay and estimate winter availability.
  Outputs reflect listing-profile predictions rather than legal or platform rules.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Predict", "Dashboard"])

with tab1:
    section("Describe the listing", "Pick an exact listing from listings.csv or set custom attributes, then click Predict.")

    raw_area_opts = O.get(model_area_col) or ["460_111"]
    cell_counts = {}
    if src_df is not None and "area_cell" in src_df.columns:
        cell_counts = src_df["area_cell"].astype(str).value_counts().to_dict()

    name_to_code = {}
    for code in raw_area_opts:
        clean_name = format_area_label(code)
        if clean_name not in name_to_code or cell_counts.get(str(code), 0) > cell_counts.get(str(name_to_code[clean_name]), 0):
            name_to_code[clean_name] = str(code)
    clean_area_names = sorted(name_to_code.keys())

    def_area_name = clean_area_names[0] if clean_area_names else "Trento"
    def_room = O["room_type"][0]
    def_prop = O["property_type"][0]
    def_acc = clamp(4, int(R["accommodates"][0]), int(R["accommodates"][1]))
    def_bed = clamp(2, int(R["bedrooms"][0]), int(R["bedrooms"][1]))
    bath_lo_i = max(1, int(round(float(R["bathrooms"][0]))))
    bath_hi_i = max(bath_lo_i + 1, int(round(float(R["bathrooms"][1]))))
    def_bath = clamp(1, bath_lo_i, bath_hi_i)
    def_ten = clamp(5.0, float(R["tenure"][0]), float(R["tenure"][1]))
    exact_amenity_count = None
    def_chosen = []
    def_lat, def_lon = None, None
    picked_listing_info = None

    if df_listings is not None and len(df_listings) > 0:
        use_exact = st.checkbox("Select exact listing from listings.csv", value=False)
        if use_exact:
            has_id = "id" in df_listings.columns
            has_name = "name" in df_listings.columns
            display_labels = []
            for idx, r in df_listings.iterrows():
                lid = str(r["id"]) if has_id else str(idx)
                lname = str(r["name"]).strip() if (has_name and pd.notna(r["name"])) else "Untitled listing"
                larea = format_area_label(r.get("area_cell", "460_111"))
                display_labels.append(f"[{lid}] {lname} — {larea}")

            selected_label = st.selectbox("Choose listing", display_labels, key="exact_listing_select")
            sel_pos = display_labels.index(selected_label)
            row_l = df_listings.iloc[sel_pos]
            picked_listing_info = row_l

            cell_val = str(row_l.get("area_cell", name_to_code[def_area_name]))
            mapped_area_name = format_area_label(cell_val)
            if mapped_area_name not in name_to_code:
                name_to_code[mapped_area_name] = cell_val
                clean_area_names = sorted(name_to_code.keys())
            def_area_name = mapped_area_name

            if "room_type" in df_listings.columns and pd.notna(row_l["room_type"]):
                rt_str = str(row_l["room_type"])
                if rt_str not in O["room_type"]:
                    O["room_type"] = [rt_str] + list(O["room_type"])
                def_room = rt_str

            if "property_type" in df_listings.columns and pd.notna(row_l["property_type"]):
                def_prop = str(row_l["property_type"])

            if "accommodates" in df_listings.columns and pd.notna(row_l["accommodates"]):
                def_acc = clamp(int(float(row_l["accommodates"])), int(R["accommodates"][0]), int(R["accommodates"][1]))
            if "bedrooms" in df_listings.columns and pd.notna(row_l["bedrooms"]):
                def_bed = clamp(int(float(row_l["bedrooms"])), int(R["bedrooms"][0]), int(R["bedrooms"][1]))
            if "bathrooms_text" in df_listings.columns and pd.notna(row_l["bathrooms_text"]):
                def_bath = clamp(parse_baths_int(row_l["bathrooms_text"]), bath_lo_i, bath_hi_i)
            elif "bathrooms" in df_listings.columns and pd.notna(row_l["bathrooms"]):
                def_bath = clamp(max(1, int(round(float(row_l["bathrooms"])))), bath_lo_i, bath_hi_i)
            if "hosts_time_as_host_years" in df_listings.columns and pd.notna(row_l["hosts_time_as_host_years"]):
                def_ten = clamp(float(row_l["hosts_time_as_host_years"]), float(R["tenure"][0]), float(R["tenure"][1]))
            if "latitude" in df_listings.columns and pd.notna(row_l["latitude"]):
                def_lat = float(row_l["latitude"])
            if "longitude" in df_listings.columns and pd.notna(row_l["longitude"]):
                def_lon = float(row_l["longitude"])

            if "amenities" in df_listings.columns and pd.notna(row_l["amenities"]):
                am_list = parse_amenities_raw(row_l["amenities"])
                exact_amenity_count = len(am_list)
                low_am = [x.lower() for x in am_list]
                matched = []
                for ak in meta["key_amenities"]:
                    slug = ak.lower().replace(" ", "_")
                    kws = AMENITY_KEYWORDS.get(slug, [ak.lower()])
                    if any(w in item for item in low_am for w in kws):
                        matched.append(ak)
                def_chosen = matched

    with st.container(border=True):
        c1, c2, c3 = st.columns(3, gap="large")
        c1.markdown('<div class="ctitle">Location & Type</div>', unsafe_allow_html=True)
        selected_area_name = c1.selectbox(
            "Area / Municipality",
            clean_area_names,
            index=clean_area_names.index(def_area_name) if def_area_name in clean_area_names else 0,
        )
        area = name_to_code[selected_area_name]
        room = c1.selectbox(
            "Room type",
            O["room_type"],
            index=O["room_type"].index(def_room) if def_room in O["room_type"] else 0,
        )

        c2.markdown('<div class="ctitle">Space & Capacity</div>', unsafe_allow_html=True)
        acc_lo, acc_hi = int(R["accommodates"][0]), int(R["accommodates"][1])
        bed_lo, bed_hi = int(R["bedrooms"][0]), int(R["bedrooms"][1])
        acc = c2.number_input("Guest capacity", acc_lo, acc_hi, def_acc, step=1)
        bed = c2.number_input("Bedrooms", bed_lo, bed_hi, def_bed, step=1)
        bath = c2.number_input("Bathrooms", bath_lo_i, bath_hi_i, int(def_bath), step=1)

        c3.markdown('<div class="ctitle">Host & Amenities</div>', unsafe_allow_html=True)
        ten_lo, ten_hi = float(R["tenure"][0]), float(R["tenure"][1])
        ten = c3.slider("Host tenure (years)", ten_lo, ten_hi, def_ten, step=0.5)
        chosen = c3.multiselect(
            "Key amenities",
            meta["key_amenities"],
            default=[x for x in def_chosen if x in meta["key_amenities"]],
            placeholder="Select amenities",
        )

        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
        run_pred = st.button("Predict", type="primary")

    if def_lat is not None and def_lon is not None and latlon_to_cell(def_lat, def_lon) == str(area):
        lat_val, lon_val = def_lat, def_lon
    else:
        lat_val, lon_val = 46.07, 11.12
        if "_" in str(area):
            try:
                lat_i, lon_i = map(int, str(area).split("_", 1))
                lat_val, lon_val = lat_i / 10.0 + 0.05, lon_i / 10.0 + 0.05
            except ValueError:
                pass

    n_am_val = exact_amenity_count if exact_amenity_count is not None else max(int(meta["defaults"]["n_amenities"]), len(chosen))

    rec = {
        "area_cell": area,
        "neighbourhood_cleansed": selected_area_name,
        "room_type": room,
        "property_type": def_prop,
        "latitude": lat_val,
        "longitude": lon_val,
        "accommodates": acc,
        "bedrooms": bed,
        "beds": bed,
        "bathrooms": int(bath),
        "bath_shared": 1 if (picked_listing_info is not None and "shared" in str(picked_listing_info.get("bathrooms_text", "")).lower()) else 0,
        "host_years": ten,
        "host_tenure_years": ten,
        "amenity_count": n_am_val,
        "n_amenities": n_am_val,
    }
    for a in meta["key_amenities"]:
        slug = a.replace(" ", "_").replace("/", "_")
        flag = int(a in chosen)
        rec["am_" + slug] = flag
        rec["amen_" + slug] = flag

    X_clf = build_aligned_df([rec], clf, cat_cols, num_cols, clf_feats)
    X_reg = build_aligned_df([rec], reg, cat_cols, num_cols, reg_feats)

    if run_pred:
        try:
            p = float(clf.predict_proba(X_clf)[0, 1])
            avail = float(reg.predict(X_reg)[0])
        except (AttributeError, ValueError, KeyError) as e:
            st.error(f"Prediction failed ({type(e).__name__}: {e}). Re-run the notebook to refresh artifacts.")
            st.stop()

        thr = float(meta["threshold"])
        strict = p >= thr
        label = "Stricter winter stay policy" if strict else "No marked winter restriction"
        color = ACCENT_RED if strict else ACCENT_GREEN
        pct = min(max(p, 0.0), 1.0) * 100

        area_share = D.get("by_area", {}).get(selected_area_name, D.get("by_area", {}).get(area, 0.0))

        section("Result")
        r1, r2 = st.columns([2, 1], gap="large")
        r1.markdown(
            f"""
            <div class="result" style="--c:{color}">
              <span class="tag">{label}</span>
              <div class="big">{p:.0%}</div>
              <div class="sub">probability of a stricter winter policy</div>
              <div class="bar">
                <div class="fill" style="width:{pct:.0f}%"></div>
                <div class="thr" style="left:{min(max(thr, 0), 1) * 100:.0f}%"></div>
              </div>
              <div class="legend"><span>0%</span><span>Threshold {thr:.0%}</span><span>100%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        r2.markdown(
            kpi("Estimated winter availability", f"{min(max(avail, 0.0), 1.0):.0%}", "share of Dec–Feb days open")
            + kpi(
                f"Stricter share in {selected_area_name}",
                f"{float(area_share):.0%}",
                "area baseline",
            ),
            unsafe_allow_html=True,
        )
        if picked_listing_info is not None:
            st.caption(
                f"Listing ID: {picked_listing_info.get('id', 'N/A')} · "
                f"Reported min nights: {picked_listing_info.get('minimum_nights', 'N/A')} · "
                f"Availability 90d: {picked_listing_info.get('availability_90', 'N/A')}"
            )
        st.caption(f"Classifier: {meta['clf_model']} · Availability model: {meta['reg_model']}")
    else:
        st.markdown(
            '<div class="note">Click <b>Predict</b> to run the models on the current listing inputs.</div>',
            unsafe_allow_html=True,
        )

with tab2:
    section("Overview", "Key summary metrics across the analysed listing matrix.")
    k1, k2, k3 = st.columns(3, gap="large")
    k1.markdown(kpi("Listings analysed", f"{int(D.get('n_listings', 0)):,}", "cleaned Trentino listings"), unsafe_allow_html=True)
    k2.markdown(
        kpi("Stricter winter policy", f"{float(D.get('share_restrictive', 0.0)):.0%}", "overall restrictive share"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi("Decision threshold", f"{float(meta['threshold']):.2f}", "tuned classification cutoff"),
        unsafe_allow_html=True,
    )

    section("Policy patterns", "Share of listings classed as stricter in winter.")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        raw_area_dict = D.get("by_area") or {}
        grouped_areas = {}
        for k, v in raw_area_dict.items():
            clean_k = format_area_label(k)
            grouped_areas.setdefault(clean_k, []).append(float(v))
        readable_area_series = pd.Series(
            {k: sum(vals) / len(vals) for k, vals in grouped_areas.items()}
        ).sort_values(ascending=False)
        if len(readable_area_series) > 15:
            readable_area_series = readable_area_series.head(15)
        chart_card("By area", "Top 15 Trentino areas by stricter share.", bar_h(readable_area_series, ACCENT_TEAL))
    with g2:
        chart_card("By room type", "Share by room type.", bar_v(pd.Series(D.get("by_room") or {}), ACCENT_TEAL))

    cap_pairs = []
    for k_cap, v_cap in (D.get("by_capacity") or {"2": 0.0}).items():
        try:
            cap_pairs.append((int(float(k_cap)), float(v_cap)))
        except (ValueError, TypeError):
            continue
    cap_pairs.sort(key=lambda item: item[0])
    cdf = pd.DataFrame(cap_pairs or [(2, 0.0)], columns=["cap", "value"])
    cap_chart = style_chart(
        alt.Chart(cdf)
        .mark_line(color=ACCENT_RED, strokeWidth=3, point=alt.OverlayMarkDef(color=ACCENT_RED, size=70))
        .encode(
            x=alt.X("cap:O", title="Guest capacity", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("value:Q", title=None, axis=alt.Axis(format=".0%")),
            tooltip=[
                alt.Tooltip("cap:O", title="Capacity"),
                alt.Tooltip("value:Q", title="Share", format=".0%"),
            ],
        )
    )

    hist = D.get("winter_gap_hist") or [0]
    gap_labels = D.get("winter_gap_labels")
    if not gap_labels or len(gap_labels) != len(hist):
        gap_labels = [str(i - 5) for i in range(len(hist))]

    g3, g4 = st.columns(2, gap="large")
    with g3:
        chart_card("By guest capacity", "Stricter share across guest capacities.", cap_chart)
    with g4:
        chart_card(
            "Winter minus off-season minimum nights",
            "Listing count by minimum-night gap (-5 to +10+).",
            bar_v(pd.Series(hist, index=gap_labels), ACCENT_BAR, pct=False),
        )
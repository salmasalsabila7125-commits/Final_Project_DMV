import os, base64
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MeanShift, estimate_bandwidth
from sklearn.mixture import GaussianMixture
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import silhouette_score, davies_bouldin_score

st.set_page_config(page_title="Mall Customer Insights", page_icon="🛍️", layout="wide")

PINK="#D95F87"; PINK_LIGHT="#FCE7EE"; GREEN="#78966F"; GREEN_DARK="#456344"
CREAM="#FFF9F5"; INK="#393B36"; MUTED="#625F5A"
PALETTE=["#D95F87","#78966F","#E8A0B5","#A8B99A","#B98A9C","#C6D4B9","#A96D83","#D8B7A5"]
GENDER_COLORS={"Female":PINK,"Male":GREEN}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');
html,body,[class*="css"]{{font-family:'DM Sans',sans-serif;color:{INK};}}
.stApp{{background:linear-gradient(135deg,#FFF9F5 0%,#FFF5F7 52%,#F3F8F0 100%);}}
[data-testid="stSidebar"]{{background:linear-gradient(180deg,#FCE7EE 0%,#EFF5E9 100%);border-right:1px solid #eadde0;}}
[data-testid="stSidebar"] *{{color:{INK} !important;}}
.hero{{background:linear-gradient(115deg,#F4C0CF 0%,#FCE9EE 48%,#DCE9D4 100%);padding:25px 30px;border-radius:24px;border:1px solid #ead5d9;margin-bottom:20px;}}
.hero h1{{font-family:'Playfair Display',serif;font-size:36px;color:#403238;margin:0;}}
.hero p{{color:#344F35;font-size:15px;margin:8px 0 0;line-height:1.6;}}
.eyebrow{{color:{GREEN_DARK};text-transform:uppercase;letter-spacing:2px;font-weight:800;font-size:11px;}}
.metric{{background:#fff;border:1px solid #E8DDE0;border-radius:18px;padding:17px 19px;box-shadow:0 5px 18px rgba(88,60,70,.06);min-height:105px;}}
.metric .label{{color:#625D5B;font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.7px;}}
.metric .value{{color:#302D2C;font-size:29px;font-weight:800;margin-top:5px;}}
.metric .hint{{color:{GREEN_DARK};font-size:12px;margin-top:4px;font-weight:600;}}
.section-title{{font-family:'Playfair Display',serif;font-size:25px;color:#403638;margin:8px 0 3px;}}
.stMarkdown,.stCaption,label,[data-testid="stWidgetLabel"]{{color:#393633 !important;}}
.stCaption{{color:#625F5A !important;}}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div{{background:#fff !important;color:#302D2C !important;}}
div[data-baseweb="select"] *,div[data-baseweb="input"] *{{color:#302D2C !important;}}
[data-baseweb="popover"],[data-baseweb="menu"]{{background:#fff !important;}}
[data-baseweb="menu"] *{{color:#302D2C !important;}}
.stMultiSelect [data-baseweb="tag"]{{background:#F4C3D1 !important;color:#392D31 !important;}}
.stButton>button,.stDownloadButton>button{{border-radius:12px;background:{GREEN_DARK};color:white;border:0;}}
div[data-testid="stTabs"] button{{border-radius:12px 12px 0 0;color:#456344 !important;background:#F1E9E9 !important;font-weight:700 !important;}}
div[data-testid="stTabs"] button[aria-selected="true"]{{color:white !important;background:{PINK} !important;border-bottom:3px solid {GREEN_DARK} !important;}}
div[data-testid="stTabs"] button[aria-selected="false"]{{color:{GREEN_DARK} !important;}}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section{{background:#FFFDFD !important;border:1px dashed #C9AEB7 !important;}}
[data-testid="stSidebar"] [data-testid="stFileUploader"] button{{background:#E8F0E4 !important;color:#344F35 !important;}}
[data-testid="stSidebar"] div[data-baseweb="select"]>div{{background:#FFFDFB !important;}}
[data-testid="stSidebar"] div[data-baseweb="select"] *{{color:{INK} !important;}}
[data-testid="stSlider"] [role="slider"]{{background:{PINK} !important;border-color:{PINK} !important;}}
div[data-testid="stDataFrame"]{{border:1px solid #E5DADD;border-radius:14px;overflow:hidden;background:white !important;}}
hr{{border-color:#E5DADD;}}
footer{{visibility:hidden;}}
</style>
""",unsafe_allow_html=True)

def metric_card(label,value,hint=""):
    st.markdown(f'<div class="metric"><div class="label">{label}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>',unsafe_allow_html=True)

def show_plot(fig,height=420):
    fig.update_layout(template="simple_white",paper_bgcolor="#FFF9F7",plot_bgcolor="#FFFFFF",
        font=dict(color=GREEN_DARK,family="DM Sans"),legend=dict(font=dict(color=GREEN_DARK),title=dict(font=dict(color=GREEN_DARK))),
        margin=dict(l=12,r=12,t=38,b=12),height=height)
    fig.update_xaxes(color=GREEN_DARK,gridcolor="#EAE1E2",title_font_color=GREEN_DARK,tickfont_color=GREEN_DARK)
    fig.update_yaxes(color=GREEN_DARK,gridcolor="#EAE1E2",title_font_color=GREEN_DARK,tickfont_color=GREEN_DARK)
    st.plotly_chart(fig,use_container_width=True)

def gif_html(path,width=145):
    with open(path,"rb") as f: b64=base64.b64encode(f.read()).decode("ascii")
    st.markdown(f'<img src="data:image/gif;base64,{b64}" width="{width}" alt="Illustration of a person shopping" style="display:block;margin:auto;background:transparent;">',unsafe_allow_html=True)

def load_data():
    up = st.sidebar.file_uploader("Upload Mall_Customers.csv", type=["csv"])
    if up is not None: return pd.read_csv(up)
    for p in ["Mall_Customers.csv", "data/Mall_Customers.csv"]:
        if os.path.exists(p): return pd.read_csv(p)

def title(t): st.markdown(f'<div class="section-title">{t}</div>', unsafe_allow_html=True)
def table(d, **kw): st.dataframe(d, use_container_width=True, **kw)

st.sidebar.markdown("## Mall Customer Analytics")
df = load_data()
if df is None:
    st.info("Upload Mall_Customers.csv in the left panel to start."); st.stop()
INC, SPD = "Annual Income (k$)", "Spending Score (1-100)"
F, NUM = [INC, SPD], ["Age", INC, SPD]
missing = [c for c in ["CustomerID", "Gender"] + NUM if c not in df.columns]
if missing:
    st.error("Missing columns: " + ", ".join(missing)); st.stop()
df = df[["CustomerID", "Gender"] + NUM].dropna()
X = df[F]; Xs = StandardScaler().fit_transform(X)

page = st.sidebar.radio("NAVIGATION", ["Overview", "Data Preprocessing", "Exploratory Data Analysis",
    "K-Means Clustering", "Agglomerative Clustering", "GMM, DBSCAN & Mean Shift",
    "Model Comparison", "Business Insights", "Check a Customer"])
st.sidebar.markdown("---")
k = st.sidebar.slider("Number of clusters (K)", 2, 8, 5, help="Applies to K-Means, Agglomerative and GMM.")

labels = {
    "K-Means": KMeans(k, random_state=42, n_init=10).fit_predict(Xs),
    "Agglomerative": AgglomerativeClustering(k).fit_predict(Xs),
    "GMM": GaussianMixture(k, random_state=42, n_init=10).fit_predict(Xs),
    "DBSCAN": DBSCAN(eps=0.35, min_samples=5).fit_predict(Xs),
    "Mean Shift": MeanShift(bandwidth=estimate_bandwidth(Xs, quantile=0.15)).fit_predict(Xs),
}
rows = []
for m, l in labels.items():
    ok = l != -1
    rows.append({"Method": m, "Clusters": len(set(l[ok])), "Noise": int((~ok).sum()),
                 "Silhouette": silhouette_score(Xs[ok], l[ok]), "Davies-Bouldin": davies_bouldin_score(Xs[ok], l[ok])})
scores = pd.DataFrame(rows)

def describe(inc, spd):
    if 40 <= inc <= 70 and 35 <= spd <= 65:
        return "Average Customers", "Use product bundles to keep them coming back."
    if inc > df[INC].mean():
        if spd > df[SPD].mean(): return "Premium Targets", "Offer loyalty programs and premium products."
        return "Careful High Earners", "Send personalized promotions to raise their interest."
    if spd > df[SPD].mean(): return "Young Spenders" , "Offer discounts and reward points."
    return "Budget Customers", "Offer value deals with a lower marketing priority."

cent = df.assign(c=labels["K-Means"]).groupby("c")[F].mean()
info = {c: describe(r[INC], r[SPD]) for c, r in cent.iterrows()}
names = [v[0] for v in info.values()]
seg = {c: v[0] if names.count(v[0]) == 1 else f"{v[0]} ({c})" for c, v in info.items()}
df["Segment"] = [seg[c] for c in labels["K-Means"]]

def scatter(color, ttl, data=df):
    show_plot(px.scatter(data, x=INC, y=SPD, color=color, title=ttl, color_discrete_sequence=PALETTE,
                         hover_data=["CustomerID", "Gender", "Age"]), 450)

def profile(col, data=df):
    p = data.groupby(col).agg(Customers=("Age", "size"), Age=("Age", "mean"), Income=(INC, "mean"),
        Spending=(SPD, "mean"), Female_pct=("Gender", lambda g: 100 * (g == "Female").mean())).round(1)
    p.columns = ["Customers", "Average age", "Average income (k$)", "Average spending", "Female (%)"]
    return p

def cluster_page(m):
    d = df.assign(Cluster=labels[m].astype(str))
    scatter("Cluster", f"{m} result", d)
    st.markdown("### Cluster profile"); p = profile("Cluster", d); table(p)
    a, b = st.columns(2)
    with a: show_plot(px.histogram(d, x="Cluster", color="Gender", barmode="group", title="Gender per cluster", color_discrete_map=GENDER_COLORS), 350)
    with b: show_plot(px.bar(p.reset_index(), x="Cluster", y="Average age", title="Average age per cluster", color_discrete_sequence=[GREEN]), 350)
    s = scores.set_index("Method").loc[m]
    a, b = st.columns(2)
    with a: metric_card("Silhouette Score", f"{s['Silhouette']:.4f}", "Higher is better")
    with b: metric_card("Davies-Bouldin Index", f"{s['Davies-Bouldin']:.4f}", "Lower is better")

a, b = st.columns([1, 5], vertical_alignment="center")
with a:
    if os.path.exists("assets/shopping.gif"): gif_html("assets/shopping.gif", 145)
with b:
    st.markdown('<div class="hero"><div class="eyebrow">Customer intelligence dashboard</div><h1>Mall Customer Insights</h1><p>Customer segmentation based on <b>Annual Income</b> and <b>Spending Score</b>. Explore each group and find marketing opportunities.</p></div>', unsafe_allow_html=True)

if page == "Overview":
    title("Dataset summary")
    for col, args in zip(st.columns(4), [("Customers", len(df), "In the dataset"),
            ("Average age", f"{df.Age.mean():.1f}", "Years"), ("Average income", f"{df[INC].mean():.1f}", "k$ per year"),
            ("Average spending", f"{df[SPD].mean():.1f}", "Score 1-100")]):
        with col: metric_card(*args)
    st.markdown("### Analysis flow\n1. Data preprocessing\n2. Exploratory data analysis\n3. Clustering with five methods\n4. Profiling and evaluation\n5. Business strategy and new customer check")
    scatter("Segment", "Customer segments (K-Means)")

elif page == "Data Preprocessing":
    title("Data preprocessing")
    for col, args in zip(st.columns(3), [("Missing values", int(df.isnull().sum().sum()), "After cleaning"),
            ("Duplicate rows", int(df.duplicated().sum()), "All columns"), ("Dataset size", f"{len(df)} × 5", "Rows × columns")]):
        with col: metric_card(*args)
    st.markdown("### Clustering variables"); table(X.describe().round(2))
    sc = pd.DataFrame(Xs, columns=F)
    a, b = st.columns(2)
    with a: show_plot(px.scatter(X, x=INC, y=SPD, title="Before standardization", color_discrete_sequence=[PINK]), 350)
    with b: show_plot(px.scatter(sc, x=INC, y=SPD, title="After standardization", color_discrete_sequence=[GREEN]), 350)
    st.caption("StandardScaler puts both variables on a comparable scale.")

elif page == "Exploratory Data Analysis":
    title("Exploratory data analysis")
    table(df[NUM].describe().round(2))
    for tab, col in zip(st.tabs(["Age", "Income", "Spending score"]), NUM):
        with tab: show_plot(px.histogram(df, x=col, nbins=15, marginal="rug", color_discrete_sequence=[PINK]), 360)
    g = df.Gender.value_counts().rename_axis("Gender").reset_index(name="Customers")
    a, b = st.columns(2)
    with a: show_plot(px.pie(g, names="Gender", values="Customers", hole=.55, color="Gender", color_discrete_map=GENDER_COLORS, title="Gender share"), 350)
    with b:
        ag = df.groupby(pd.cut(df.Age, [0, 25, 35, 50, 120], labels=["18-25", "26-35", "36-50", "51+"]), observed=True)[SPD].mean()
        show_plot(px.bar(x=ag.index.astype(str), y=ag.values, labels={"x": "Age group", "y": "Average spending score"}, title="Spending score by age", color_discrete_sequence=[GREEN]), 350)
    show_plot(px.imshow(df[NUM].corr(), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=["#B94D76", "#FFF9F5", "#456344"], title="Correlation"), 380)
    st.write(f"Age and spending score are negatively correlated ({df.Age.corr(df[SPD]):.2f}). Income and spending score have almost no linear relationship ({df[INC].corr(df[SPD]):.2f}).")

elif page == "K-Means Clustering":
    title("K-Means clustering")
    fits = [KMeans(i, random_state=42, n_init=10).fit(Xs) for i in range(1, 11)]
    a, b = st.columns(2)
    with a: show_plot(px.line(x=list(range(1, 11)), y=[f.inertia_ for f in fits], markers=True, labels={"x": "K", "y": "WCSS"}, title="Elbow method"), 350)
    with b: show_plot(px.line(x=list(range(2, 11)), y=[silhouette_score(Xs, f.labels_) for f in fits[1:]], markers=True, labels={"x": "K", "y": "Silhouette"}, title="Silhouette score by K"), 350)
    cluster_page("K-Means")

elif page == "Agglomerative Clustering":
    title("Agglomerative hierarchical clustering")
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(linkage(Xs, method="ward"), truncate_mode="lastp", p=30, leaf_rotation=90, ax=ax)
    ax.set_title("Dendrogram (Ward linkage)"); ax.set_ylabel("Euclidean distance")
    st.pyplot(fig); plt.close(fig)
    st.caption("A higher merge distance means the merged groups are more different.")
    cluster_page("Agglomerative")

elif page == "GMM, DBSCAN & Mean Shift":
    title("Additional clustering methods")
    note = {"GMM": "Gives each customer a probability of belonging to each cluster.",
            "DBSCAN": "Finds dense groups. Cluster -1 marks noise (unusual customers).",
            "Mean Shift": "Chooses the number of clusters automatically."}
    for tab, m in zip(st.tabs(list(note)), note):
        with tab:
            st.write(note[m]); scatter("Cluster", f"{m} result", df.assign(Cluster=labels[m].astype(str)))
    st.markdown("### Why these settings?")
    a, b = st.columns(2)
    with a: show_plot(px.line(x=list(range(2, 9)), y=[GaussianMixture(i, random_state=42, n_init=10).fit(Xs).bic(Xs) for i in range(2, 9)], markers=True, labels={"x": "Components", "y": "BIC (lower is better)"}, title="GMM model selection"), 350)
    with b:
        res = []
        for e in [0.3, 0.35, 0.4, 0.5]:
            l = DBSCAN(eps=e, min_samples=5).fit_predict(Xs); ok = l != -1
            res.append({"eps": e, "Clusters": len(set(l[ok])), "Noise": int((~ok).sum()), "Silhouette": round(silhouette_score(Xs[ok], l[ok]), 3)})
        st.write("DBSCAN eps test"); table(pd.DataFrame(res), hide_index=True)

elif page == "Model Comparison":
    title("Model comparison")
    table(scores.round(4), hide_index=True)
    a, b = st.columns(2)
    for col, m in zip((a, b), ["Silhouette", "Davies-Bouldin"]):
        with col: show_plot(px.bar(scores, x="Method", y=m, color="Method", color_discrete_sequence=PALETTE, title=m), 350)
    full = scores[scores.Noise == 0]
    st.success(f"Among methods that assign every customer, {full.loc[full.Silhouette.idxmax(), 'Method']} has the highest Silhouette and {full.loc[full['Davies-Bouldin'].idxmin(), 'Method']} has the lowest Davies-Bouldin. The differences between the top methods can be very small.")
    st.caption("DBSCAN excludes noise points from its scores, so it is not directly comparable.")

elif page == "Business Insights":
    title("Business insights")
    gen = st.multiselect("Gender", ["Female", "Male"], default=["Female", "Male"])
    lo, hi = int(df.Age.min()), int(df.Age.max())
    ages = st.slider("Age range", lo, hi, (lo, hi))
    view = df[df.Gender.isin(gen) & df.Age.between(*ages)]
    if view.empty: st.info("No customers match these filters.")
    else:
        table(profile("Segment", view))
        n = view.Segment.value_counts().rename_axis("Segment").reset_index(name="Customers")
        show_plot(px.bar(n, x="Segment", y="Customers", color="Segment", color_discrete_sequence=PALETTE, title="Segment size"), 350)
        for c, s in seg.items():
            if s in set(view.Segment):
                with st.expander(s): st.write(info[c][1])
    st.markdown("### Deeper view: adding age")
    X3 = StandardScaler().fit_transform(df[NUM])
    d3 = df.assign(Group=KMeans(6, random_state=42, n_init=10).fit_predict(X3).astype(str))
    st.write("K-Means with age, income and spending score (6 groups) separates younger and older customers. Its scores are not comparable with the two-variable models.")
    table(profile("Group", d3))
    st.download_button("⬇️ Download clustered data", df.assign(**{m: l for m, l in labels.items()}).to_csv(index=False).encode(), "mall_customers_clustered.csv", "text/csv")

else:
    title("Check a customer segment")
    tree = DecisionTreeClassifier(max_depth=4, random_state=42)
    acc = cross_val_score(tree, X, df.Segment, cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean()
    tree.fit(X, df.Segment)
    a, b = st.columns(2)
    with a: inc = st.number_input(INC, 15, 137, 60)
    with b: spd = st.number_input(SPD, 1, 99, 50)
    res = tree.predict(pd.DataFrame([[inc, spd]], columns=F))[0]
    st.success(f"Segment: {res}")
    st.write(next(info[c][1] for c, s in seg.items() if s == res))
    st.caption(f"Decision tree cross-validation accuracy: {acc:.0%}. This measures how well it copies the K-Means segments, not real customer behavior.")
    with st.expander("Show decision rules"):
        t, rules = tree.tree_, []
        def walk(node, lim):
            if t.children_left[node] == -1:
                row = {"Segment": tree.classes_[t.value[node][0].argmax()]}
                for col, (low, high) in zip(F, lim):
                    if low is None and high is None: row[col] = "Any"
                    elif low is None: row[col] = f"≤ {high:g}"
                    elif high is None: row[col] = f"> {low:g}"
                    else: row[col] = f"> {low:g} and ≤ {high:g}"
                rules.append(row); return
            i, cut = t.feature[node], t.threshold[node]
            left, right = [list(x) for x in lim], [list(x) for x in lim]
            left[i][1], right[i][0] = cut, cut
            walk(t.children_left[node], left); walk(t.children_right[node], right)
        walk(0, [[None, None], [None, None]])
        table(pd.DataFrame(rules).sort_values("Segment"), hide_index=True)

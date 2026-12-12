import os
import base64
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

st.set_page_config(page_title="Mall Customer Insights", page_icon="🛍️", layout="wide")

PINK = "#D95F87"
PINK_LIGHT = "#FCE7EE"
GREEN = "#78966F"
GREEN_DARK = "#456344"
CREAM = "#FFF9F5"
INK = "#393B36"
MUTED = "#625F5A"
PALETTE = ["#D95F87", "#78966F", "#E7A85F", "#8A83B8", "#5D9C96", "#C77E9D", "#9BAE68"]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');
html, body, [class*="css"] {{ font-family:'DM Sans',sans-serif; color:{INK}; }}
.stApp {{ background:linear-gradient(135deg,#FFF9F5 0%,#FFF5F7 48%,#F3F8F0 100%); }}
[data-testid="stSidebar"] {{ background:linear-gradient(180deg,#FCE7EE 0%,#EFF5E9 100%); border-right:1px solid #eadde0; }}
[data-testid="stSidebar"] * {{ color:{INK} !important; }}
.hero {{ background:linear-gradient(115deg,#F4C0CF 0%,#FCE9EE 48%,#DCE9D4 100%); padding:25px 30px; border-radius:24px; border:1px solid #ead5d9; margin-bottom:20px; }}
.hero h1 {{ font-family:'Playfair Display',serif; font-size:36px; color:#403238; margin:0; }}
.hero p {{ color:#454940; font-size:15px; margin:8px 0 0 0; line-height:1.6; }}
.eyebrow {{ color:{GREEN_DARK}; text-transform:uppercase; letter-spacing:2px; font-weight:800; font-size:11px; }}
.metric {{ background:#FFFFFF; border:1px solid #E8DDE0; border-radius:18px; padding:17px 19px; box-shadow:0 5px 18px rgba(88,60,70,.06); min-height:108px; }}
.metric .label {{ color:#625D5B; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.7px; }}
.metric .value {{ color:#302D2C; font-size:29px; font-weight:800; margin-top:5px; }}
.metric .hint {{ color:#456344; font-size:12px; margin-top:4px; font-weight:600; }}
.section-title {{ font-family:'Playfair Display',serif; font-size:25px; color:#403638; margin:8px 0 3px 0; }}
.section-sub {{ color:#625F5A; font-size:13px; margin-bottom:14px; }}
.stMarkdown, .stCaption, label, [data-testid="stWidgetLabel"] {{ color:#393633 !important; }}
.stCaption {{ color:#625F5A !important; }}
/* Selectors and filters: light surfaces with readable dark text */
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {{ background:#FFFFFF !important; border:1px solid #DCCFD2 !important; color:#302D2C !important; }}
div[data-baseweb="select"] *, div[data-baseweb="input"] * {{ color:#302D2C !important; }}
[data-baseweb="popover"] {{ background:#FFFFFF !important; }}
[data-baseweb="menu"] {{ background:#FFFFFF !important; }}
[data-baseweb="menu"] * {{ color:#302D2C !important; }}
.stMultiSelect [data-baseweb="tag"] {{ background:#F4C3D1 !important; color:#392D31 !important; }}
.stMultiSelect [data-baseweb="tag"] * {{ color:#392D31 !important; }}
.stButton>button, .stDownloadButton>button {{ border-radius:12px; background:{GREEN_DARK}; color:white; border:0; }}
.stButton>button:hover, .stDownloadButton>button:hover {{ background:#344F35; color:white; }}
/* Tabs: both active and inactive labels remain clearly visible */
div[data-testid="stTabs"] button {{ border-radius:12px 12px 0 0; color:#51464A !important; background:#F3E9EB !important; font-weight:700 !important; }}
div[data-testid="stTabs"] button[aria-selected="true"] {{ color:#FFFFFF !important; background:#D95F87 !important; border-bottom:3px solid #456344 !important; }}
div[data-testid="stTabs"] button[aria-selected="false"] {{ color:#51464A !important; background:#F1E9E9 !important; }}
div[data-testid="stTabs"] button:hover {{ color:#456344 !important; background:#E6F0E3 !important; }}
/* Sidebar controls and file uploader use soft, light surfaces */
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{ background:#FFFDFD !important; border:1px dashed #C9AEB7 !important; }}
[data-testid="stSidebar"] [data-testid="stFileUploader"] button {{ background:#E8F0E4 !important; color:#344F35 !important; border:1px solid #B8C9B1 !important; }}
[data-testid="stSidebar"] div[data-baseweb="select"] > div,
[data-testid="stSidebar"] div[data-baseweb="input"] > div {{ background:#FFFFFF !important; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{ color:#393633 !important; }}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {{ background:#D95F87 !important; }}
/* Data table container stays light */
div[data-testid="stDataFrame"] {{ border:1px solid #E5DADD; border-radius:14px; overflow:hidden; background:#FFFFFF !important; color:#393633 !important; }}
div[data-testid="stDataFrame"] [role="grid"], div[data-testid="stDataFrame"] canvas {{ background:#FFFFFF !important; color:#393633 !important; }}
hr {{ border-color:#E5DADD; }}

/* Strong contrast: explanatory copy, chart labels, tables and navigation */
.stMarkdown, .stMarkdown p, .stMarkdown li, .stCaption,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
[data-testid="stDataFrame"], [data-testid="stDataFrame"] * {{ color:#315B43 !important; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stSlider"] label {{ color:#315B43 !important; font-weight:600 !important; }}
/* Hot-pink clustering method selector with dark-green text */
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
 background:#E95D91 !important; border:1px solid #D94C82 !important; border-radius:10px !important;
}}
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] *,
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] span {{ color:#244B35 !important; font-weight:700 !important; }}
/* Clear tab states */
div[data-testid="stTabs"] button[aria-selected="false"] {{ color:#315B43 !important; background:#E7F0E3 !important; opacity:1 !important; }}
div[data-testid="stTabs"] button[aria-selected="true"] {{ color:#FFFFFF !important; background:#E95D91 !important; opacity:1 !important; }}
/* Dark-green Plotly labels are also set in show_plot below */

footer {{visibility:hidden;}}
</style>
""", unsafe_allow_html=True)

def metric_card(label, value, hint=""):
    st.markdown(f'<div class="metric"><div class="label">{label}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>', unsafe_allow_html=True)

def show_plot(fig, height=None):
    # Force a consistent light chart canvas and readable labels on every Plotly chart.
    fig.update_layout(
        template="simple_white",
        paper_bgcolor="#FFF9F7",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#315B43", family="DM Sans"),
        legend=dict(font=dict(color="#315B43"), title=dict(font=dict(color="#315B43"))),
        margin=dict(l=12, r=12, t=24, b=12),
    )
    fig.update_xaxes(color="#315B43", title_font=dict(color="#315B43"), tickfont=dict(color="#315B43"), gridcolor="#EAE1E2", zerolinecolor="#D9CDCF")
    fig.update_yaxes(color="#315B43", title_font=dict(color="#315B43"), tickfont=dict(color="#315B43"), gridcolor="#EAE1E2", zerolinecolor="#D9CDCF")
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, use_container_width=True)

def animated_gif(path, width=160):
    # Embed the original GIF bytes in an HTML img tag; st.image may show only frame 1.
    asset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    if not os.path.exists(asset_path):
        st.caption("Ilustrasi belanja tidak ditemukan. Pastikan file assets/shopping.gif tersedia.")
        return
    with open(asset_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    st.markdown(
        f'<img src="data:image/gif;base64,{encoded}" width="{width}" '
        'style="display:block;margin:auto;background:transparent;" alt="Ilustrasi orang berbelanja">',
        unsafe_allow_html=True
    )

def load_data():
    uploaded = st.sidebar.file_uploader("Upload Mall_Customers.csv", type=["csv"])
    if uploaded is not None:
        return pd.read_csv(uploaded)
    for candidate in ["Mall_Customers.csv", "data/Mall_Customers.csv"]:
        if os.path.exists(candidate):
            return pd.read_csv(candidate)
    return None

st.sidebar.markdown("## Mall Customer Analytics")
st.sidebar.caption("Mall Customer Segmentation")
df = load_data()
if df is None:
    st.markdown('<div class="hero"><div class="eyebrow">Customer intelligence dashboard</div><h1>Mall Customer Insights</h1><p>Memahami pola pendapatan dan perilaku belanja pelanggan melalui clustering.</p></div>', unsafe_allow_html=True)
    st.info("Upload file **Mall_Customers.csv** melalui panel kiri untuk membuka dashboard interaktif.")
    st.markdown("**Kolom yang dibutuhkan:** `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`.")
    st.stop()

required = ["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error("Kolom berikut belum ditemukan: " + ", ".join(missing))
    st.stop()
df = df[required].copy().dropna()
df["Gender"] = df["Gender"].astype(str)
features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

st.sidebar.markdown("---")
page = st.sidebar.radio("NAVIGASI", ["Overview", "Customer Segmentation", "Cluster Profile", "Model Evaluation", "Business Insights"])
method = st.sidebar.selectbox("Metode clustering", ["K-Means", "Agglomerative"])
k = st.sidebar.slider("Jumlah cluster", min_value=2, max_value=10, value=5)
if method == "K-Means":
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
else:
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
work = df.copy()
work["Cluster"] = labels.astype(int).astype(str)
work["Cluster label"] = "Cluster " + work["Cluster"]
sil = silhouette_score(Xs, labels) if len(set(labels)) > 1 else np.nan
dbi = davies_bouldin_score(Xs, labels) if len(set(labels)) > 1 else np.nan

header_gif, header_text = st.columns([1, 5], vertical_alignment="center")
with header_gif:
    animated_gif("assets/shopping.gif", width=150)
with header_text:
    st.markdown('<div class="hero"><div class="eyebrow">CUSTOMER INTELLIGENCE DASHBOARD</div><h1>Mall Customer Insights</h1><p>Dashboard segmentasi pelanggan berdasarkan <b>Annual Income</b> dan <b>Spending Score</b>. Jelajahi karakteristik setiap kelompok dan temukan peluang strategi pemasaran.</p></div>', unsafe_allow_html=True)

if page == "Overview":
    st.markdown('<div class="section-title">Dashboard overview</div><div class="section-sub">Ringkasan dataset dan hasil clustering sesuai pengaturan di sidebar.</div>', unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    with a: metric_card("Total pelanggan", f"{len(work):,}", "Jumlah baris data")
    with b: metric_card("Jumlah cluster", f"{k}", method)
    with c: metric_card("Rata-rata usia", f"{work.Age.mean():.1f}", "Tahun")
    with d: metric_card("Rata-rata income", f"${work[features[0]].mean():.1f}k", "Annual income")
    left,right = st.columns([1.5,1])
    with left:
        st.markdown("#### Peta segmentasi pelanggan")
        fig = px.scatter(work, x=features[0], y=features[1], color="Cluster label",
                         hover_data=["CustomerID","Gender","Age"], color_discrete_sequence=PALETTE,
                         labels={features[0]:"Annual Income (k$)",features[1]:"Spending Score"})
        fig.update_traces(marker=dict(size=11,opacity=.85,line=dict(width=1,color="white")))
        fig.update_layout(template="simple_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFDFC", font=dict(color="#315B43",family="DM Sans"), xaxis=dict(gridcolor="#E9E2DF",zerolinecolor="#D8CFCC"), yaxis=dict(gridcolor="#E9E2DF",zerolinecolor="#D8CFCC"),
                          legend_title_text="Segment", margin=dict(l=10,r=10,t=20,b=10), height=420)
        show_plot(fig)
    with right:
        st.markdown("#### Komposisi gender")
        gender = work.Gender.value_counts().rename_axis("Gender").reset_index(name="Jumlah")
        figg = px.pie(gender,names="Gender",values="Jumlah",hole=.62,color_discrete_sequence=[PINK,GREEN])
        figg.update_traces(textposition="inside",textinfo="percent+label")
        figg.update_layout(showlegend=False,margin=dict(l=5,r=5,t=10,b=5),height=270,paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(figg,use_container_width=True)
        metric_card("Silhouette score", f"{sil:.4f}", "Semakin tinggi umumnya semakin baik")
    st.markdown("#### Distribusi karakteristik pelanggan")
    t1,t2,t3 = st.tabs(["Usia","Pendapatan","Spending score"])
    with t1:
        fig=px.histogram(work,x="Age",nbins=18,color_discrete_sequence=[PINK],opacity=.9)
        fig.update_layout(template="simple_white",height=280,margin=dict(l=5,r=5,t=10,b=5))
        show_plot(fig)
    with t2:
        fig=px.histogram(work,x=features[0],nbins=18,color_discrete_sequence=[GREEN])
        fig.update_layout(template="simple_white",height=280,margin=dict(l=5,r=5,t=10,b=5))
        show_plot(fig)
    with t3:
        fig=px.histogram(work,x=features[1],nbins=18,color_discrete_sequence=[PINK])
        fig.update_layout(template="simple_white",height=280,margin=dict(l=5,r=5,t=10,b=5))
        show_plot(fig)

elif page == "Customer Segmentation":
    st.markdown('<div class="section-title">Customer segmentation</div><div class="section-sub">Pilih segmen untuk mengeksplorasi posisi pelanggan berdasarkan income dan spending score.</div>', unsafe_allow_html=True)
    selected = st.multiselect("Tampilkan cluster", options=sorted(work["Cluster"].unique(),key=int), default=sorted(work["Cluster"].unique(),key=int), format_func=lambda x:f"Cluster {x}")
    view=work[work.Cluster.isin(selected)]
    fig=px.scatter(view,x=features[0],y=features[1],color="Cluster label",hover_name="CustomerID",
                   hover_data=["Gender","Age"],color_discrete_sequence=PALETTE,
                   labels={features[0]:"Annual Income (k$)",features[1]:"Spending Score"})
    fig.update_traces(marker=dict(size=13,opacity=.88,line=dict(width=1.2,color="white")))
    fig.update_layout(template="simple_white",height=520,plot_bgcolor="#FFFDFC",paper_bgcolor="rgba(0,0,0,0)",font=dict(color="#315B43",family="DM Sans"),legend_title="Segmen",xaxis=dict(gridcolor="#E9E2DF"),yaxis=dict(gridcolor="#E9E2DF"))
    show_plot(fig)
    st.markdown("#### Data pelanggan")
    st.dataframe(view[["CustomerID","Gender","Age"]+features+["Cluster label"]],use_container_width=True,hide_index=True)
    st.download_button("⬇️ Download data dengan label cluster",view.to_csv(index=False).encode("utf-8"),"mall_customers_clustered.csv","text/csv")

elif page == "Cluster Profile":
    st.markdown('<div class="section-title">Cluster profile</div><div class="section-sub">Bandingkan rata-rata usia, pendapatan, spending score, dan jumlah anggota pada setiap cluster.</div>', unsafe_allow_html=True)
    profile=work.groupby("Cluster").agg(
        **{"Jumlah Pelanggan":("CustomerID","count"),"Rata-rata Usia":("Age","mean"),
           "Rata-rata Income (k$)":(features[0],"mean"),"Rata-rata Spending Score":(features[1],"mean")}
    ).reset_index()
    profile["Persentase (%)"]=profile["Jumlah Pelanggan"]/len(work)*100
    c1,c2=st.columns(2)
    with c1:
        fig=px.bar(profile,x="Cluster",y="Jumlah Pelanggan",color="Cluster",text="Jumlah Pelanggan",color_discrete_sequence=PALETTE)
        fig.update_layout(template="simple_white",showlegend=False,height=330,margin=dict(l=5,r=5,t=20,b=5))
        show_plot(fig)
    with c2:
        fig=px.scatter(profile,x="Rata-rata Income (k$)",y="Rata-rata Spending Score",size="Jumlah Pelanggan",
                       color="Cluster",text="Cluster",color_discrete_sequence=PALETTE)
        fig.update_traces(textposition="top center")
        fig.update_layout(template="simple_white",height=330,margin=dict(l=5,r=5,t=20,b=5))
        show_plot(fig)
    st.dataframe(profile.round(2),use_container_width=True,hide_index=True)
    st.markdown("#### Komposisi gender per cluster")
    gender_cluster=pd.crosstab(work["Cluster label"],work["Gender"]).reset_index()
    melt=gender_cluster.melt(id_vars="Cluster label",var_name="Gender",value_name="Jumlah")
    fig=px.bar(melt,x="Cluster label",y="Jumlah",color="Gender",barmode="group",color_discrete_sequence=[PINK,GREEN])
    fig.update_layout(template="simple_white",height=330,margin=dict(l=5,r=5,t=20,b=5))
    show_plot(fig)

elif page == "Model Evaluation":
    st.markdown('<div class="section-title">Model evaluation</div><div class="section-sub">Evaluasi kualitas clustering menggunakan dua metrik yang digunakan dalam notebook.</div>', unsafe_allow_html=True)
    a,b=st.columns(2)
    with a: metric_card("Silhouette score",f"{sil:.4f}","Rentang -1 hingga 1; nilai lebih tinggi lebih baik")
    with b: metric_card("Davies-Bouldin index",f"{dbi:.4f}","Nilai lebih rendah umumnya lebih baik")
    st.markdown("#### Perbandingan jumlah cluster")
    rows=[]
    for kk in range(2,11):
        if method=="K-Means":
            lab=KMeans(n_clusters=kk,random_state=42,n_init=10).fit_predict(Xs)
        else:
            lab=AgglomerativeClustering(n_clusters=kk,linkage="ward").fit_predict(Xs)
        rows.append({"Jumlah cluster":kk,"Silhouette Score":silhouette_score(Xs,lab),"Davies-Bouldin Index":davies_bouldin_score(Xs,lab)})
    met=pd.DataFrame(rows)
    tab1,tab2=st.tabs(["Silhouette Score","Davies-Bouldin Index"])
    with tab1:
        fig=px.line(met,x="Jumlah cluster",y="Silhouette Score",markers=True,color_discrete_sequence=[PINK])
        fig.add_vline(x=k,line_dash="dash",line_color=GREEN)
        fig.update_layout(template="simple_white",height=330)
        show_plot(fig)
    with tab2:
        fig=px.line(met,x="Jumlah cluster",y="Davies-Bouldin Index",markers=True,color_discrete_sequence=[GREEN])
        fig.add_vline(x=k,line_dash="dash",line_color=PINK)
        fig.update_layout(template="simple_white",height=330)
        show_plot(fig)
    st.dataframe(met.round(4),use_container_width=True,hide_index=True)
    st.caption("Catatan: garis putus-putus menandai jumlah cluster yang sedang dipilih. Hasil dapat berubah ketika metode atau jumlah cluster diubah.")

else:
    st.markdown('<div class="section-title">Business insights</div><div class="section-sub">Interpretasi otomatis berbasis posisi rata-rata cluster terhadap median dataset. Gunakan sebagai bahan rekomendasi, bukan sebagai label resmi dari algoritma.</div>', unsafe_allow_html=True)
    prof=work.groupby("Cluster").agg(n=("CustomerID","count"),income=(features[0],"mean"),spend=(features[1],"mean"),age=("Age","mean")).reset_index()
    med_i=work[features[0]].median()
    med_s=work[features[1]].median()
    cards=st.columns(min(3,len(prof)))
    for idx, row in prof.iterrows():
        hi_i=row.income>=med_i
        hi_s=row.spend>=med_s
        if hi_i and hi_s:
            title="High income • High spending"; desc="Pertimbangkan program loyalitas, layanan eksklusif, dan penawaran produk premium."
        elif hi_i and not hi_s:
            title="High income • Low spending"; desc="Coba promosi personal, rekomendasi produk, atau pengalaman belanja yang mendorong transaksi."
        elif not hi_i and hi_s:
            title="Lower income • High spending"; desc="Tawarkan bundling bernilai, promo berkala, dan program reward untuk menjaga engagement."
        else:
            title="Lower income • Low spending"; desc="Gunakan kampanye hemat, diskon produk pilihan, dan komunikasi yang relevan."
        with cards[idx%len(cards)]:
            st.markdown(f"""<div class="metric" style="margin-bottom:12px;min-height:205px">
            <div class="label">CLUSTER {int(row.Cluster)} • {int(row.n)} pelanggan</div>
            <div style="font-size:18px;font-weight:800;margin:12px 0;color:{GREEN_DARK if hi_s else PINK}">{title}</div>
            <div style="font-size:13px;color:{MUTED};line-height:1.5">{desc}</div>
            <div style="font-size:11px;color:{MUTED};margin-top:12px">Income: {row.income:.1f}k$ · Spending: {row.spend:.1f}</div>
            </div>""",unsafe_allow_html=True)
    st.info("Strategi di atas merupakan interpretasi sederhana dari rata-rata income dan spending score dibandingkan median seluruh pelanggan. Validasi kembali dengan konteks bisnis sebelum diterapkan.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#625F5A;font-size:11px;padding:5px'>Mall Customers Dataset · Interactive Clustering Dashboard</div>",unsafe_allow_html=True)

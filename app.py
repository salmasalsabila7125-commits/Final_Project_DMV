import os, base64
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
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
    st.markdown(f'<img src="data:image/gif;base64,{b64}" width="{width}" alt="Ilustrasi orang berbelanja" style="display:block;margin:auto;background:transparent;">',unsafe_allow_html=True)

def load_data():
    uploaded=st.sidebar.file_uploader("Upload Mall_Customers.csv",type=["csv"])
    if uploaded is not None: return pd.read_csv(uploaded)
    for p in ["Mall_Customers.csv","data/Mall_Customers.csv"]:
        if os.path.exists(p): return pd.read_csv(p)
    return None

st.sidebar.markdown("## Mall Customer Analytics")
st.sidebar.caption("Mall Customer Segmentation")
df=load_data()
if df is None:
    st.info("Unggah file Mall_Customers.csv di panel kiri untuk memulai.")
    st.stop()
required=["CustomerID","Gender","Age","Annual Income (k$)","Spending Score (1-100)"]
missing=[c for c in required if c not in df.columns]
if missing:
    st.error("Kolom belum lengkap: "+", ".join(missing)); st.stop()
df=df[required].copy()
if df.isnull().any().any():
    st.warning("Terdapat missing value. Baris dengan nilai kosong dikeluarkan dari analisis dashboard.")
    df=df.dropna()
df["Gender"]=df["Gender"].astype(str)
features=["Annual Income (k$)","Spending Score (1-100)"]
X=df[features]
scaler=StandardScaler()
Xs=scaler.fit_transform(X)
k=5
km=KMeans(n_clusters=k,random_state=42,n_init=10)
df["Cluster_KMeans"]=km.fit_predict(Xs)
agg=AgglomerativeClustering(n_clusters=5,linkage="ward")
df["Cluster_Agglo"]=agg.fit_predict(Xs)
sil_k=silhouette_score(Xs,df["Cluster_KMeans"])
dbi_k=davies_bouldin_score(Xs,df["Cluster_KMeans"])
sil_a=silhouette_score(Xs,df["Cluster_Agglo"])
dbi_a=davies_bouldin_score(Xs,df["Cluster_Agglo"])

st.sidebar.markdown("---")
page=st.sidebar.radio("NAVIGASI",["Overview","Data Preprocessing","Exploratory Data Analysis","K-Means Clustering","Agglomerative Clustering","Perbandingan Model","Business Insights"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Pengaturan analisis**")
k=st.sidebar.slider("Jumlah cluster (K)",2,8,5,1,help="Pengaturan ini diterapkan pada kedua metode clustering.")
km=KMeans(n_clusters=k,random_state=42,n_init=10); df["Cluster_KMeans"]=km.fit_predict(Xs)
agg=AgglomerativeClustering(n_clusters=k,linkage="ward"); df["Cluster_Agglo"]=agg.fit_predict(Xs)
sil_k=silhouette_score(Xs,df["Cluster_KMeans"]); dbi_k=davies_bouldin_score(Xs,df["Cluster_KMeans"])
sil_a=silhouette_score(Xs,df["Cluster_Agglo"]); dbi_a=davies_bouldin_score(Xs,df["Cluster_Agglo"])
st.sidebar.caption(f"Kedua metode memakai {k} cluster (label 0–{k-1}). Grafik, profil, dan evaluasi ikut diperbarui.")

# Hero repeated on each page
c1,c2=st.columns([1,5],vertical_alignment="center")
with c1: gif_html("assets/shopping.gif",145)
with c2:
    st.markdown('<div class="hero"><div class="eyebrow">Customer intelligence dashboard</div><h1>Mall Customer Insights</h1><p>Dashboard segmentasi pelanggan berdasarkan <b>Annual Income</b> dan <b>Spending Score</b>. Jelajahi karakteristik setiap kelompok dan temukan peluang strategi pemasaran.</p></div>',unsafe_allow_html=True)

if page=="Overview":
    st.markdown('<div class="section-title">Ringkasan dataset</div>',unsafe_allow_html=True)
    a,b,c,d=st.columns(4)
    with a: metric_card("Jumlah pelanggan",f"{len(df)}","Observasi dalam dataset")
    with b: metric_card("Variabel",str(len(required)),"Termasuk ID dan karakteristik")
    with c: metric_card("Gender terbanyak",df.Gender.value_counts().idxmax(),f"{df.Gender.value_counts().max()} pelanggan")
    with d: metric_card("Jumlah cluster",str(k),"Pengaturan aktif untuk kedua metode")
    st.markdown("### Alur analisis")
    st.markdown("1. **Data preprocessing** — pemeriksaan missing value, duplikasi, outlier, pemilihan variabel, dan standardisasi.")
    st.markdown("2. **EDA** — statistik deskriptif, distribusi usia/pendapatan/spending score, gender, hubungan antarvariabel, dan korelasi.")
    st.markdown("3. **Clustering** — K-Means (Elbow dan Silhouette) serta Agglomerative (dendrogram), jumlah cluster dapat diatur melalui panel samping.")
    st.markdown("4. **Profiling dan evaluasi** — karakteristik cluster, komposisi gender, rata-rata usia, Silhouette Score, dan Davies-Bouldin Index.")
    st.markdown("### Hasil evaluasi utama")
    e,f=st.columns(2)
    with e: metric_card("Silhouette K-Means",f"{sil_k:.4f}","Lebih tinggi = pemisahan cluster lebih baik")
    with f: metric_card("Silhouette Agglomerative",f"{sil_a:.4f}","Lebih tinggi = pemisahan cluster lebih baik")
    st.info("K-Means memperoleh hasil evaluasi sedikit lebih baik pada konfigurasi cluster saat ini. Selisih metrik tetap perlu dipertimbangkan bersama karakteristik dan kebutuhan segmentasi.")
    st.markdown("### Variabel yang digunakan untuk clustering")
    st.write("Annual Income (k$) dan Spending Score (1-100). Variabel Age dan Gender digunakan untuk analisis karakteristik/profil pelanggan, bukan sebagai variabel pembentuk cluster.")

elif page=="Data Preprocessing":
    st.markdown('<div class="section-title">Data preprocessing</div>',unsafe_allow_html=True)
    st.write("Tahap ini memeriksa kualitas data sebelum proses clustering.")
    a,b,c=st.columns(3)
    with a: metric_card("Missing value",str(int(df.isnull().sum().sum())),"Setelah data dibaca")
    with b: metric_card("Data duplikat",str(int(df.duplicated().sum())),"Pemeriksaan seluruh kolom")
    with c: metric_card("Ukuran dataset",f"{df.shape[0]} × {df.shape[1]}","Baris × kolom")
    st.markdown("### Ringkasan pemeriksaan kolom")
    st.dataframe(pd.DataFrame({"Tipe data":df.dtypes.astype(str),"Missing value":df.isnull().sum(),"Jumlah nilai unik":df.nunique()}),use_container_width=True)
    st.markdown("### Pemilihan variabel clustering")
    st.write("Variabel yang dipilih: **Annual Income (k$)** dan **Spending Score (1-100)**.")
    st.dataframe(X.describe().round(2),use_container_width=True)
    scaled=pd.DataFrame(Xs,columns=features)
    l,r=st.columns(2)
    with l:
        fig=px.scatter(X,x=features[0],y=features[1],title="Sebelum standardisasi",color_discrete_sequence=[PINK])
        show_plot(fig,350)
    with r:
        fig=px.scatter(scaled,x=features[0],y=features[1],title="Setelah standardisasi",color_discrete_sequence=[GREEN])
        show_plot(fig,350)
    st.markdown("### Pemeriksaan hasil standardisasi")
    st.dataframe(pd.DataFrame({"Mean":scaled.mean(),"Standar deviasi populasi":scaled.std(ddof=0)}).round(4),use_container_width=True)
    st.caption("StandardScaler digunakan agar kedua variabel memiliki skala yang sebanding dalam proses clustering.")

elif page=="Exploratory Data Analysis":
    st.markdown('<div class="section-title">Exploratory Data Analysis (EDA)</div>',unsafe_allow_html=True)
    nums=["Age","Annual Income (k$)","Spending Score (1-100)"]
    st.markdown("### Statistik deskriptif")
    st.dataframe(df[nums].describe().round(2),use_container_width=True)
    st.markdown("### Distribusi variabel numerik")
    tabs=st.tabs(["Usia","Pendapatan","Spending score"])
    for tab,col,title,color in zip(tabs,nums,["Age Distribution","Annual Income Distribution","Spending Score Distribution"],[GREEN,PINK,"#D95F87"]):
        with tab:
            fig=px.histogram(df,x=col,nbins=15,marginal="rug",title=title,color_discrete_sequence=[color])
            show_plot(fig,360)
    st.markdown("**Interpretasi distribusi:**")
    st.markdown("- Usia pelanggan sekitar 18–70 tahun; paling banyak pada rentang 30–35 tahun. Kelompok usia lebih tua jumlahnya cenderung lebih sedikit.")
    st.markdown("- Annual Income berada sekitar 15–137 k$; frekuensi tertinggi sekitar 60–80 k$, sedangkan pendapatan di atas 100 k$ relatif lebih sedikit.")
    st.markdown("- Spending Score tersebar sekitar 1–99; konsentrasi terlihat pada skor 40–60, tetapi terdapat pula nilai sangat rendah dan sangat tinggi.")
    st.markdown("### Distribusi gender")
    gender=df.Gender.value_counts().rename_axis("Gender").reset_index(name="Jumlah pelanggan")
    l,r=st.columns(2)
    with l: show_plot(px.bar(gender,x="Gender",y="Jumlah pelanggan",color="Gender",color_discrete_map=GENDER_COLORS,title="Customer Distribution by Gender"),350)
    with r: show_plot(px.pie(gender,names="Gender",values="Jumlah pelanggan",hole=.55,title="Proporsi gender",color="Gender",color_discrete_map=GENDER_COLORS),350)
    st.write("Mayoritas pelanggan adalah perempuan, yaitu 112 pelanggan (56%), sedangkan laki-laki sebanyak 88 pelanggan (44%).")
    st.markdown("### Hubungan Annual Income dan Spending Score")
    show_plot(px.scatter(df,x=features[0],y=features[1],title="Annual Income vs Spending Score",color_discrete_sequence=[PINK],hover_data=["CustomerID","Gender","Age"]),430)
    st.markdown("- Terdapat konsentrasi pelanggan pada pendapatan sekitar 40–70 k$ dan spending score 40–60.")
    st.markdown("- Ada pelanggan berpendapatan tinggi dengan spending score tinggi, serta pelanggan berpendapatan tinggi dengan spending score rendah.")
    st.markdown("- Pelanggan berpendapatan rendah juga memiliki variasi spending score yang cukup besar.")
    corr=X.corr()
    st.markdown("### Korelasi antarvariabel clustering")
    show_plot(px.imshow(corr,text_auto=".2f",color_continuous_scale=["#B94D76","#F8DDE6","#FFF9F5","#DCE9D4","#456344"],zmin=-1,zmax=1,title="Correlation between Variables"),330)
    st.write(f"Korelasi linear Annual Income dan Spending Score sebesar **{corr.iloc[0,1]:.3f}**. Hubungan linearnya sangat lemah; pendapatan tinggi belum tentu diikuti spending score tinggi.")

elif page=="K-Means Clustering":
    st.markdown('<div class="section-title">K-Means Clustering</div>',unsafe_allow_html=True)
    st.markdown("### Menentukan jumlah cluster")
    wcss=[]
    for kk in range(1,11):
        model=KMeans(n_clusters=kk,random_state=42,n_init=10).fit(Xs); wcss.append(model.inertia_)
    sils=[]
    for kk in range(2,11):
        labels=KMeans(n_clusters=kk,random_state=42,n_init=10).fit_predict(Xs)
        sils.append(silhouette_score(Xs,labels))
    l,r=st.columns(2)
    with l: show_plot(px.line(x=list(range(1,11)),y=wcss,markers=True,labels={"x":"Number of Clusters","y":"WCSS"},title="Elbow Method"),350)
    with r: show_plot(px.line(x=list(range(2,11)),y=sils,markers=True,labels={"x":"Number of Clusters","y":"Silhouette Score"},title="Silhouette Score per K"),350)
    st.dataframe(pd.DataFrame({"Jumlah cluster":range(2,11),"Silhouette Score":np.round(sils,4)}),use_container_width=True)
    st.markdown("### Hasil clustering K-Means ({k} cluster)")
    show_plot(px.scatter(df,x=features[0],y=features[1],color=df.Cluster_KMeans.astype(str),color_discrete_map={str(i):PALETTE[i] for i in range(k)},
        hover_data=["CustomerID","Gender","Age"],labels={"color":"Cluster"},title="Hasil Clustering K-Means"),470)
    prof=df.groupby("Cluster_KMeans").agg(**{"Rata-rata pendapatan":(features[0],"mean"),"Rata-rata spending score":(features[1],"mean"),"Rata-rata usia":("Age","mean"),"Jumlah pelanggan":("CustomerID","count")}).round(2)
    st.markdown("### Profil cluster K-Means")
    st.dataframe(prof,use_container_width=True)
    st.markdown("**Karakteristik setiap cluster:**")
    for cid,row in prof.iterrows():
        inc="di atas rata-rata" if row["Rata-rata pendapatan"]>df[features[0]].mean()+5 else ("di bawah rata-rata" if row["Rata-rata pendapatan"]<df[features[0]].mean()-5 else "mendekati rata-rata")
        spend="di atas rata-rata" if row["Rata-rata spending score"]>df[features[1]].mean()+5 else ("di bawah rata-rata" if row["Rata-rata spending score"]<df[features[1]].mean()-5 else "mendekati rata-rata")
        st.markdown(f"- **Cluster {cid}:** pendapatan {inc} dan spending score {spend}, dengan {int(row['Jumlah pelanggan'])} pelanggan.")
    st.markdown("### Komposisi gender dan usia")
    gender_tab=pd.crosstab(df.Cluster_KMeans,df.Gender)
    st.dataframe(gender_tab,use_container_width=True)
    ageprof=df.groupby("Cluster_KMeans").Age.mean().round(2).rename("Rata-rata usia")
    st.dataframe(ageprof,use_container_width=True)
    st.write("Cluster 0, 1, 2, dan 4 didominasi perempuan, sedangkan Cluster 3 didominasi laki-laki. Cluster 2 memiliki rata-rata usia paling muda (25,27 tahun), sedangkan Cluster 4 paling tua (45,22 tahun).")
    l,r=st.columns(2)
    with l: show_plot(px.bar(gender_tab,barmode="group",title="Gender per cluster",color_discrete_map=GENDER_COLORS),350)
    with r: show_plot(px.bar(ageprof.reset_index(),x="Cluster_KMeans",y="Rata-rata usia",title="Rata-rata usia per cluster",color_discrete_sequence=[GREEN]),350)
    st.markdown("### Evaluasi K-Means")
    a,b=st.columns(2)
    with a: metric_card("Silhouette Score",f"{sil_k:.4f}","Semakin tinggi umumnya semakin baik")
    with b: metric_card("Davies-Bouldin Index",f"{dbi_k:.4f}","Semakin rendah umumnya semakin baik")

elif page=="Agglomerative Clustering":
    st.markdown('<div class="section-title">Agglomerative Hierarchical Clustering</div>',unsafe_allow_html=True)
    st.markdown("### Dendrogram (Ward linkage)")
    Z=linkage(Xs,method="ward")
    fig,ax=plt.subplots(figsize=(12,5))
    dendrogram(Z,truncate_mode="lastp",p=30,leaf_rotation=90,leaf_font_size=9,ax=ax)
    ax.set_title("Dendrogram Agglomerative Hierarchical Clustering",color=GREEN_DARK)
    ax.set_xlabel("Cluster",color=GREEN_DARK); ax.set_ylabel("Euclidean Distance",color=GREEN_DARK)
    ax.tick_params(colors=GREEN_DARK); ax.grid(axis="y",alpha=.2)
    fig.patch.set_facecolor("#FFF9F7"); ax.set_facecolor("#FFFFFF")
    st.pyplot(fig); plt.close(fig)
    st.markdown("Dendrogram menunjukkan semakin tinggi jarak penggabungan (Euclidean Distance), semakin besar perbedaan antarkelompok yang digabungkan.")
    st.markdown("- Kelompok kiri dan tengah bergabung pada jarak relatif rendah.")
    st.markdown("- Kelompok kanan memiliki beberapa penggabungan hingga jarak sekitar 10.")
    st.markdown("- Penggabungan kelompok besar berikutnya terjadi pada jarak sekitar 15–16.")
    st.info(f"Dendrogram memperlihatkan pola penggabungan kelompok pada beberapa tingkat jarak. Untuk analisis ini, Agglomerative menggunakan {k} cluster sesuai pengaturan di panel samping; jumlah tersebut dapat diubah untuk melihat perubahan segmentasi.")
    st.markdown("### Hasil clustering Agglomerative ({k} cluster)")
    show_plot(px.scatter(df,x=features[0],y=features[1],color=df.Cluster_Agglo.astype(str),color_discrete_map={str(i):PALETTE[i] for i in range(k)},
        hover_data=["CustomerID","Gender","Age"],labels={"color":"Cluster"},title="Hasil Clustering Agglomerative"),460)
    prof=df.groupby("Cluster_Agglo").agg(**{"Rata-rata pendapatan":(features[0],"mean"),"Rata-rata spending score":(features[1],"mean"),"Rata-rata usia":("Age","mean"),"Jumlah pelanggan":("CustomerID","count")}).round(2)
    st.markdown("### Profil cluster Agglomerative")
    st.dataframe(prof,use_container_width=True)
    st.markdown("**Karakteristik setiap cluster:**")
    for cid,row in prof.iterrows():
        inc="di atas rata-rata" if row["Rata-rata pendapatan"]>df[features[0]].mean()+5 else ("di bawah rata-rata" if row["Rata-rata pendapatan"]<df[features[0]].mean()-5 else "mendekati rata-rata")
        spend="di atas rata-rata" if row["Rata-rata spending score"]>df[features[1]].mean()+5 else ("di bawah rata-rata" if row["Rata-rata spending score"]<df[features[1]].mean()-5 else "mendekati rata-rata")
        st.markdown(f"- **Cluster {cid}:** pendapatan {inc} dan spending score {spend}, dengan {int(row['Jumlah pelanggan'])} pelanggan.")
    st.markdown("### Komposisi gender dan usia")
    gender_tab=pd.crosstab(df.Cluster_Agglo,df.Gender)
    st.dataframe(gender_tab,use_container_width=True)
    ageprof=df.groupby("Cluster_Agglo").Age.mean().round(2).rename("Rata-rata usia")
    st.dataframe(ageprof,use_container_width=True)
    st.write("Cluster 3 memiliki rata-rata usia paling muda (25,33 tahun), sedangkan Cluster 4 paling tua (45,22 tahun). Cluster 0 didominasi laki-laki (18 pelanggan); Cluster 1, 2, 3, dan 4 didominasi perempuan.")
    l,r=st.columns(2)
    with l: show_plot(px.bar(gender_tab,barmode="group",title="Gender per cluster",color_discrete_map=GENDER_COLORS),350)
    with r: show_plot(px.bar(ageprof.reset_index(),x="Cluster_Agglo",y="Rata-rata usia",title="Rata-rata usia per cluster",color_discrete_sequence=[GREEN]),350)
    st.markdown("### Evaluasi Agglomerative")
    a,b=st.columns(2)
    with a: metric_card("Silhouette Score",f"{sil_a:.4f}","Semakin tinggi umumnya semakin baik")
    with b: metric_card("Davies-Bouldin Index",f"{dbi_a:.4f}","Semakin rendah umumnya semakin baik")

elif page=="Perbandingan Model":
    st.markdown('<div class="section-title">Perbandingan K-Means dan Agglomerative</div>',unsafe_allow_html=True)
    comp=pd.DataFrame({"Metode":["K-Means","Agglomerative"],"Silhouette Score":[sil_k,sil_a],"Davies-Bouldin Index":[dbi_k,dbi_a]})
    st.dataframe(comp.round(4),use_container_width=True)
    l,r=st.columns(2)
    with l: show_plot(px.bar(comp,x="Metode",y="Silhouette Score",color="Metode",color_discrete_sequence=[PINK,GREEN],title="Perbandingan Silhouette Score"),350)
    with r: show_plot(px.bar(comp,x="Metode",y="Davies-Bouldin Index",color="Metode",color_discrete_sequence=[PINK,GREEN],title="Perbandingan Davies-Bouldin Index"),350)
    st.markdown("### Interpretasi hasil perbandingan")
    st.markdown(f"- Silhouette Score K-Means sebesar **{sil_k:.4f}**, sedangkan Agglomerative sebesar **{sil_a:.4f}**. Nilai K-Means sedikit lebih tinggi.")
    st.markdown(f"- Davies-Bouldin Index K-Means sebesar **{dbi_k:.4f}**, sedangkan Agglomerative sebesar **{dbi_a:.4f}**. Nilai K-Means lebih rendah.")
    st.success("Berdasarkan kedua metrik tersebut, K-Means memberikan kualitas pengelompokan sedikit lebih baik pada konfigurasi ini. Namun, selisih nilai evaluasi relatif kecil sehingga performa kedua metode tergolong berdekatan.")
    st.caption("Silhouette Score: semakin tinggi umumnya semakin baik. Davies-Bouldin Index: semakin rendah umumnya semakin baik.")

elif page=="Business Insights":
    st.markdown('<div class="section-title">Business Insights</div>',unsafe_allow_html=True)
    st.write("Bagian ini merangkum peluang strategi berdasarkan karakteristik kelompok pelanggan. Strategi berikut merupakan implikasi dari profil kelompok, bukan prediksi model.")
    st.markdown("### Peluang strategi berdasarkan K-Means")
    business_profile=df.groupby("Cluster_KMeans").agg(**{"Rata-rata pendapatan":(features[0],"mean"),"Rata-rata spending score":(features[1],"mean"),"Jumlah pelanggan":("CustomerID","count")}).round(2)
    for cid,row in business_profile.iterrows():
        inc="relatif tinggi" if row["Rata-rata pendapatan"]>df[features[0]].mean() else "relatif rendah"
        spend="relatif tinggi" if row["Rata-rata spending score"]>df[features[1]].mean() else "relatif rendah"
        if inc=="relatif tinggi" and spend=="relatif tinggi": idea="Pertimbangkan penawaran produk premium dan program loyalitas."
        elif inc=="relatif tinggi": idea="Pertimbangkan promosi terarah untuk meningkatkan aktivitas belanja."
        elif spend=="relatif tinggi": idea="Tawarkan produk yang relevan dengan preferensi belanja dan tetap memperhatikan keterjangkauan."
        else: idea="Pertimbangkan produk ekonomis, diskon, atau paket bernilai terjangkau."
        with st.expander(f"Cluster {cid} — {int(row['Jumlah pelanggan'])} pelanggan"):
            st.write(f"Pendapatan {inc}; spending score {spend}.")
            st.write(idea)
    st.markdown("### Hal yang perlu diperhatikan")
    st.markdown("- Segmentasi dibentuk dari Annual Income dan Spending Score; usia dan gender dipakai untuk memperkaya pemahaman profil.")
    st.markdown("- Komposisi gender dan rata-rata usia berbeda pada masing-masing metode, sehingga interpretasi profil perlu merujuk pada metode yang dipilih.")
    st.markdown("- Hasil K-Means dan Agglomerative hampir serupa berdasarkan metrik evaluasi, tetapi penomoran cluster antar-metode tidak boleh dianggap identik.")
    st.markdown("### Unduh data hasil clustering")
    export=df.copy()
    st.download_button("⬇️ Download data dengan label kedua metode",export.to_csv(index=False).encode("utf-8"),"mall_customers_clustered.csv","text/csv")

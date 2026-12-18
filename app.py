"""VisualSearch — Interface Streamlit. A placer à la racine du dépôt."""
from pathlib import Path
from io import BytesIO
import hashlib
import tempfile
import html

import numpy as np
import cv2
import pandas as pd
import streamlit as st
import plotly.express as px
from PIL import Image, ImageOps
from streamlit_option_menu import option_menu

from src.search.search import ImageSearchEngine
from src.features.preprocess import load_image, preprocess_image
from src.features.extract import extract_features
from src.features.lbp import LBP_POINTS, LBP_RADIUS, LBP_METHOD
from src.features.hog import (
    HOG_ORIENTATIONS, HOG_PIXELS_PER_CELL, HOG_CELLS_PER_BLOCK, HOG_BLOCK_NORM
)
from src.training.transform import transform_blocks, fuse_blocks
from skimage.feature import local_binary_pattern, hog

st.set_page_config(page_title="VisualSearch", page_icon="🔎",
                   layout="wide", initial_sidebar_state="collapsed")

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "dataset"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
PURPLE = "#6345f5"
COLORS = ["#6345f5", "#5399f7", "#c3b5ff"]
SPLITS = {"train": "Train", "val": "Validation", "test": "Test"}

# Design commun aux quatre pages. Aucun fichier CSS externe nécessaire.
st.markdown("""
<style>
:root{--ink:#10104b;--purple:#6345f5;--blue:#244ff7;--line:#e1e3f2}
.stApp{color:var(--ink);background:
 radial-gradient(ellipse at 0% 0%,#cddcfb 0,transparent 25%),
 radial-gradient(ellipse at 100% 0%,#d9cbff 0,transparent 29%),
 linear-gradient(125deg,#f2f5fd,#f9f9fd 45%,#eef0fd);}
[data-testid="stHeader"]{background:transparent;height:0}
[data-testid="stSidebar"],[data-testid="stToolbar"],#MainMenu,footer{display:none!important}
.block-container{max-width:1480px;padding:1rem 3rem 2rem}
[data-testid="stMarkdownContainer"] p{color:#4d5276}
h1,h2,h3,h4{color:var(--ink)!important;letter-spacing:-.045em}
.brand{display:flex;align-items:center;gap:12px;font-size:2rem;font-weight:850;
 color:var(--ink);letter-spacing:-.065em;white-space:nowrap;padding:4px 0}
.logo-icon{color:var(--purple);font-size:2.2rem;line-height:1}
.navline{height:1px;background:#dfe1f0;margin:4px 0 10px}
.hero{text-align:center;margin:4px 0 17px}
.hero h1{font-size:clamp(2rem,3.4vw,3.1rem);line-height:1.13;margin:0;font-weight:850}
.gradient{background:linear-gradient(100deg,#244ff7,#a12ee8);
 -webkit-background-clip:text;background-clip:text;color:transparent}
.hero .underline{height:5px;width:70px;border-radius:10px;margin:7px auto;
 background:linear-gradient(90deg,#2695f9,#982ce1)}
.hero p{font-size:1.12rem;margin:0;color:#626783}
.page-title{display:flex;align-items:center;gap:15px;margin:10px 0 15px}
.page-title h1{font-size:2.5rem;margin:0;padding:0;font-weight:850}
.page-title p{margin:0;color:#626783;font-size:1.08rem}
.stat{display:flex;align-items:center;gap:18px;padding:13px 22px;background:#fff;
 border:1px solid var(--line);border-radius:17px;box-shadow:0 6px 16px #3e4da011}
.stat-icon{display:grid;place-items:center;width:54px;height:54px;flex-shrink:0;
 border-radius:13px;background:linear-gradient(135deg,#e4e4ff,#f0eaff);color:var(--purple)}
.stat small{display:block;font-size:.95rem;font-weight:650;color:var(--ink)}
.stat strong{font-size:2rem;font-weight:850;line-height:1.14;color:#4030dc;letter-spacing:-.04em}
[data-testid="stVerticalBlockBorderWrapper"]{background:#ffffffb8;border-radius:17px!important;
 border-color:#e1e3f2!important;box-shadow:0 4px 12px #2a31660a}
[data-testid="stFileUploaderDropzone"]{min-height:85px;border:0!important;background:transparent!important;
 display:flex;justify-content:center;align-items:center;padding:0!important}
[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"]{display:none!important}
[data-testid="stFileUploaderDropzone"] button{background:linear-gradient(100deg,#1785f7,#6741f1,#9b29e8)!important;
 color:white!important;border:none!important;border-radius:12px;min-width:220px;min-height:44px;
 font-size:1rem;font-weight:700;box-shadow:0 5px 12px #5035db35}
.upload-title{text-align:center;line-height:1.2;margin-top:2px}
.upload-title strong{display:block;font-size:1.45rem;color:var(--ink)}
.upload-title small{color:#505579;font-size:.92rem}
.upload-icon{display:flex;justify-content:center;color:#6345f5;margin:2px 0 8px}
.st-key-upload_panel{border:1px dashed #7962ee!important;border-radius:17px;
 background:#eeebff80;padding:12px 18px 4px!important}
[data-testid="stImage"] img{border-radius:12px!important}
.result-title{font-size:1rem;font-weight:750;color:var(--ink);margin:1px 0}
.result-score{font-weight:750;color:#264df0;font-size:.94rem}
.result-sub{font-size:.77rem;color:#666a85}
.pill{display:inline-block;background:#def7e8;color:#16824a;border-radius:30px;
 padding:4px 9px;font-size:.8rem;font-weight:700}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{
 border-radius:10px;font-weight:650;min-height:40px}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"]{
 background:linear-gradient(100deg,#3456f9,#7935ef);border:none;color:#fff}
[data-testid="stMetric"]{background:#fff;border:1px solid #e1e3f2;border-radius:16px;padding:15px}
[data-testid="stMetricValue"]{color:#4030dc;font-weight:800}
.empty{text-align:center;color:#737a9b;padding:28px 12px}
.section{font-size:1.35rem;font-weight:800;color:var(--ink);letter-spacing:-.025em}
@media(max-width:800px){.block-container{padding:1rem}.brand{font-size:1.5rem}
 .stat{padding:12px;gap:10px}.stat strong{font-size:1.5rem}.stat-icon{width:38px;height:38px}}
</style>
""", unsafe_allow_html=True)

# Petites icônes de l'identité graphique (éléments décoratifs).
ICONS = {
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8" cy="9" r="1.5"/><path d="m3 17 5-5 4 4 3-3 6 6"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7l10-5Z"/><path d="m2 12 10 5 10-5M2 17l10 5 10-5"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4"/>',
    "upload": '<path d="M7 17H6a4 4 0 0 1-1-8 7 7 0 0 1 13-2 5 5 0 0 1 0 10h-1M12 21V11m-4 4 4-4 4 4"/>',
    "search": '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5M3 7V3h4m10 0h4v4M3 17v4h4"/>',
    "chart": '<path d="M4 20V12m5 8V7m5 13V3m5 17V9"/>',
    "network": '<circle cx="12" cy="5" r="3"/><circle cx="5" cy="19" r="3"/><circle cx="19" cy="19" r="3"/><path d="m10 8-4 8m8-8 4 8M8 19h8"/>'
}

def icon(name, size=32):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" '
            'fill="none" stroke="currentColor" stroke-width="1.8" '
            'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            + ICONS[name] + '</svg>')

def markup(value):
    st.markdown(value, unsafe_allow_html=True)

def safe(value):
    return html.escape(str(value))

def fingerprint(path):
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)

@st.cache_resource
def load_engine(model_version, index_version):
    return ImageSearchEngine()

@st.cache_data
def load_csv(path, version):
    return pd.read_csv(path)

def read_csv(path):
    return load_csv(str(path), fingerprint(path))

try:
    model_version = fingerprint(ARTIFACTS / "model.joblib")
    index_version = fingerprint(ARTIFACTS / "index.npz")
    engine = load_engine(model_version, index_version)
    manifest = read_csv(ROOT / "data" / "manifest.csv")
except Exception as error:
    st.error(f"Impossible de charger VisualSearch : {error}")
    st.info("Vérifiez les images dans data/dataset et lancez python -m src.search.build_index.")
    st.stop()

def stat_card(name, value, symbol):
    markup(f'<div class="stat"><div class="stat-icon">{icon(symbol)}</div>'
           f'<div><small>{safe(name)}</small><strong>{safe(value)}</strong></div></div>')

def statistics():
    a, b, c = st.columns(3)
    with a: stat_card("Images indexées", f"{len(engine.vectors):,}".replace(",", " "), "image")
    with b: stat_card("Catégories", len(set(engine.labels)), "layers")
    with c: stat_card("Dimensions", engine.vectors.shape[1], "chip")

def heading(title, subtitle, symbol):
    markup(f'<div class="page-title"><div class="stat-icon">{icon(symbol,36)}</div>'
           f'<div><h1>{safe(title)}</h1><p>{safe(subtitle)}</p></div></div>')

def thumb(path, size=(420, 240)):
    with Image.open(path) as im:
        return ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), size,
                            method=Image.Resampling.LANCZOS)

def show_image(path, size=(420, 240)):
    try:
        st.image(thumb(path, size), use_container_width=True)
    except (OSError, ValueError):
        st.warning("Image indisponible.")

def chart(fig, height=290):
    fig.update_layout(height=height, margin=dict(l=10, r=12, t=12, b=12),
                      font=dict(color="#22234e", size=12),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend_title_text="")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# Menu horizontal commun à toutes les pages.
brand, nav = st.columns([1.05, 3.4], vertical_alignment="center")
with brand:
    markup(f'<div class="brand"><span class="logo-icon">{icon("search",39)}</span>VisualSearch</div>')
with nav:
    selected = option_menu(None, ["Recherche", "Dataset", "Analyse visuelle", "Évaluation"],
        icons=["search", "database", "image", "bar-chart-line"],
        orientation="horizontal", default_index=0, key="navigation",
        styles={
            "container":{"padding":"4px","background-color":"transparent"},
            "icon":{"font-size":"19px"},
            "nav-link":{"font-size":"16px","font-weight":"650","color":"#10104b",
                        "border-radius":"12px","margin":"3px","--hover-color":"#e7e2ff"},
            "nav-link-selected":{"background-color":"#6345f5","color":"white",
                                 "background-image":"linear-gradient(100deg,#2454f8,#7837ed)"}
        })
markup('<div class="navline"></div>')

# PAGE 1 — Recherche : upload pleine largeur, paramètres en dessous, 5 cartes.
def page_search():
    markup('<div class="hero"><h1>Recherche visuelle <span class="gradient">intelligente</span></h1>'
           '<div class="underline"></div><p>Trouvez des images similaires dans votre collection.</p></div>')
    statistics()
    with st.container(key="upload_panel"):
        markup(f'<div class="upload-icon">{icon("upload",48)}</div>'
               '<div class="upload-title"><strong>Importer une image</strong><small>JPG, JPEG, PNG</small></div>')
        upload = st.file_uploader("Choisir une image", type=["jpg","jpeg","png"],
                                  label_visibility="collapsed",
                                  key=f"query_file_{st.session_state.get('upload_generation', 0)}")
    valid = False
    raw = None
    preview = None
    saved = st.session_state.get("analysis_image")
    filename = None
    if upload is not None:
        raw, filename = upload.getvalue(), upload.name
    elif saved is not None:
        raw, filename = saved
    if raw is not None:
        try:
            with Image.open(BytesIO(raw)) as image:
                preview = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"),
                                       (360, 210), method=Image.Resampling.LANCZOS)
            valid = True
            st.session_state["analysis_image"] = (raw, filename)
        except Exception:
            st.error("Image illisible. Choisissez un fichier JPG ou PNG valide.")

    if saved is not None or valid:
        if st.button("Effacer l’image", key="clear_query"):
            for key in ("analysis_image", "query_result", "query_signature"):
                st.session_state.pop(key, None)
            st.session_state["upload_generation"] = st.session_state.get("upload_generation", 0) + 1
            st.rerun()

    with st.container(border=True):
        imcol, info, params, metriccol = st.columns([1.05,1.25,2.3,1.65], gap="medium")
        with imcol:
            if valid: st.image(preview, use_container_width=True)
            else: markup('<div class="empty">Aperçu de l’image</div>')
        with info:
            st.markdown("**Image requête**")
            status_slot = st.empty()
            timing_slot = st.empty()
        with params:
            st.markdown("**Paramètres de recherche**")
            top_k = st.slider("Nombre de résultats (Top-K)", 1, 20, 5, key="search_k")
        with metriccol:
            st.write("")
            metric = st.selectbox("Métrique de similarité", ["cosine","euclidean"],
                format_func=lambda x: {"cosine":"Cosinus","euclidean":"Euclidienne"}[x])
        signature = None
        if valid:
            signature = (hashlib.sha256(raw).hexdigest(), top_k, metric, model_version, index_version)
            if st.session_state.get("query_signature") != signature:
                st.session_state.pop("query_result", None)
                st.session_state.pop("query_signature", None)
                try:
                    with st.spinner("Recherche en cours..."):
                        with tempfile.TemporaryDirectory() as folder:
                            path = Path(folder) / ("query" + Path(filename).suffix.lower())
                            path.write_bytes(raw)  # octets originaux pour SHA-256
                            response = engine.search(path, top_k=top_k, metric=metric)
                    st.session_state["query_result"] = response
                    st.session_state["query_signature"] = signature
                except Exception as error:
                    st.error(f"Recherche impossible : {error}")
        response = (st.session_state.get("query_result")
                    if valid and st.session_state.get("query_signature") == signature else None)
        if response:
            status_slot.markdown('<span class="pill">✓ Recherche terminée</span>', unsafe_allow_html=True)
            timing_slot.caption(f"{response['search_time_ms']:.2f} ms".replace(".",","))
        else:
            status_slot.caption("En attente d’une image")

    with st.container(border=True):
        markup('<div class="section">Images similaires</div>')
        if not response:
            markup('<div class="empty">Importez une image pour afficher les résultats.</div>')
            return
        results = response["results"]
        for start in range(0, len(results), 5):
            cols = st.columns(5, gap="small")
            for col, item in zip(cols, results[start:start+5]):
                with col:
                    with st.container(border=True):
                        show_image(item["image_path"])
                        score = f"{item['score']:.4f}".replace(".",",")
                        label = "Score" if metric == "cosine" else "Distance"
                        markup(f'<div class="result-title">Top {item["rank"]} · {safe(item["label"])}</div>'
                               f'<div class="result-score">{label} : {score}</div>')
        left,right = st.columns([3,1])
        left.caption(f"{response['candidates']} images comparées • "
                     + ("Cosinus : plus élevé = plus proche." if metric=="cosine" else
                        "Euclidienne : plus faible = plus proche."))
        export = pd.DataFrame(results).drop(columns=["image_path"], errors="ignore")
        right.download_button("Exporter CSV", export.to_csv(index=False).encode("utf-8"),
                              "visualsearch_results.csv", "text/csv")

# PAGE 2 — Dataset : filtres, collection de catégories, graphiques à droite.
def page_dataset():
    heading("Dataset", "Explorez les images et les catégories de votre collection.", "layers")
    statistics()
    gallery, stats = st.columns([3.1, 1.1], gap="medium")
    with gallery:
        with st.form("dataset_filters", border=True):
            a,b,c,d = st.columns([2,1.15,1.45,.85], vertical_alignment="bottom")
            with a: query = st.text_input("Rechercher une catégorie", placeholder="Ex. Leopards")
            with b: split = st.selectbox("Split", ["Tous","train","val","test"],
                format_func=lambda v: SPLITS.get(v,v))
            with c: category = st.selectbox("Catégorie", ["Toutes"] + sorted(manifest.label.unique()))
            with d: apply = st.form_submit_button("Filtrer", type="primary", use_container_width=True)
        if apply or "dataset_filter" not in st.session_state:
            st.session_state.dataset_filter = (query,split,category)
            st.session_state.dataset_page = 1
        query,split,category = st.session_state.dataset_filter
        filtered = manifest.copy()
        if query.strip():
            filtered = filtered[filtered.label.str.contains(query.strip(),case=False,regex=False)]
        if split != "Tous": filtered = filtered[filtered.split == split]
        if category != "Toutes": filtered = filtered[filtered.label == category]
        # Toutes les catégories : une miniature représentative par classe.
        # Une catégorie sélectionnée : toutes ses images, paginées.
        grouped = category == "Toutes"
        if grouped:
            items = filtered.groupby("label",sort=True).first().reset_index()
            counts = filtered.label.value_counts().to_dict()
        else:
            items = filtered.reset_index(drop=True)
            counts = filtered.label.value_counts().to_dict()
        page_size = 10
        last = max(1,(len(items)+page_size-1)//page_size)
        page = min(st.session_state.get("dataset_page",1),last)
        if items.empty:
            st.info("Aucune image ne correspond aux filtres.")
        else:
            st.caption(f"{len(filtered)} images · {filtered.label.nunique()} catégories")
            visible = items.iloc[(page-1)*page_size:page*page_size]
            for start in range(0,len(visible),5):
                columns = st.columns(5,gap="small")
                for col,(_,row) in zip(columns,visible.iloc[start:start+5].iterrows()):
                    with col:
                        with st.container(border=True):
                            show_image(DATASET / row.relative_path,(420,265))
                            markup(f'<div class="result-title">{safe(row.label)}</div>')
                            if grouped:
                                st.caption(f"{counts[row.label]} images · {SPLITS.get(split,'Tous les splits')}")
                            else:
                                st.caption(f"{row.image_id} · {SPLITS.get(row.split,row.split)}")
        _, prev, middle, nxt, _ = st.columns([1.5,1,1.4,1,1.5])
        if prev.button("‹",disabled=page<=1,use_container_width=True,key="dataset_prev"):
            st.session_state.dataset_page = page-1
            st.rerun()
        middle.markdown(f"<div style='text-align:center;padding:9px'>{page} / {last}</div>",unsafe_allow_html=True)
        if nxt.button("›",disabled=page>=last,use_container_width=True,key="dataset_next"):
            st.session_state.dataset_page = page+1
            st.rerun()
    with stats:
        with st.container(border=True):
            st.markdown("**Répartition du dataset**")
            counts = manifest.split.value_counts().reindex(["train","val","test"],fill_value=0)
            frame = pd.DataFrame({"Partition":[SPLITS[x] for x in counts.index],"Images":counts.values})
            fig = px.pie(frame,names="Partition",values="Images",hole=.67,
                         color_discrete_sequence=COLORS)
            fig.update_traces(sort=False,textinfo="none")
            fig.add_annotation(text=f"<b>{len(manifest):,}</b><br>images".replace(","," "),
                               x=.5,y=.5,showarrow=False,font_size=16)
            fig.update_layout(legend=dict(orientation="h",yanchor="top",y=-.06))
            chart(fig,250)
            for name,value in zip(frame.Partition,frame.Images):
                st.caption(f"{name} : {value} ({value/len(manifest):.0%})")
        with st.container(border=True):
            st.markdown("**Images par catégorie**")
            classes = manifest.label.value_counts().sort_index()
            view = classes.iloc[:8]
            frame = pd.DataFrame({"Catégorie":view.index,"Images":view.values})
            fig = px.bar(frame,x="Catégorie",y="Images",color_discrete_sequence=[PURPLE])
            fig.update_layout(xaxis_title=None,yaxis_title=None)
            fig.update_xaxes(tickangle=-45)
            chart(fig,260)
            st.caption(f"{len(classes)} catégories · {classes.min()} à {classes.max()} images par catégorie")

# PAGE 3 — Évaluation : chiffres réels de metrics.csv et du modèle.
def page_evaluation():
    heading("Évaluation", "Comparez les performances du modèle sur des images de test.", "chart")
    try:
        metrics = read_csv(REPORTS / "metrics.csv")
        weights_results = read_csv(REPORTS / "weights_results.csv")
        optimized = metrics[metrics.method == "PCA + poids optimises"]
        baseline = metrics[metrics.method == "Baseline brute"]
        p1 = optimized.loc[optimized.k == 1,"precision"].iloc[0]
        p5 = optimized.loc[optimized.k == 5,"precision"].iloc[0]
        p5_base = baseline.loc[baseline.k == 5,"precision"].iloc[0]
        map5 = optimized.loc[optimized.k == 5,"map"].iloc[0]
    except Exception as error:
        st.error(f"Rapport indisponible : {error}")
        return
    a,b,c,d = st.columns(4)
    a.metric("Precision@1",f"{p1:.2%}")
    b.metric("Precision@5",f"{p5:.2%}",f"{(p5-p5_base)*100:+.2f} pts")
    c.metric("mAP@5",f"{map5:.2%}")
    d.metric("Réduction des dimensions",f"{1-engine.vectors.shape[1]/8238:.2%}")
    with st.container(border=True):
        st.subheader("Comparaison des méthodes")
        metric = st.radio("Métrique",["precision","recall","map"],horizontal=True,
                          format_func=lambda v: {"precision":"Precision@K","recall":"Recall@K","map":"mAP@K"}[v])
        data = metrics.assign(Valeur=metrics[metric]*100,
                              Top=metrics.k.map(lambda k:f"Top {k}"))
        fig = px.bar(data,x="Top",y="Valeur",color="method",barmode="group",
                     color_discrete_sequence=["#b8b3d5","#5399f7",PURPLE],text_auto=".1f")
        fig.update_layout(yaxis_title="%",xaxis_title=None,
                          legend=dict(orientation="h",y=-.17))
        fig.update_yaxes(range=[0,100])
        chart(fig,370)
    left,right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Poids optimisés")
            w = engine.model["weights"]
            for name in ["hsv","lbp","hog"]:
                st.write(f"{name.upper()} : {w[name]:.0%}")
                st.progress(float(w[name]))
            st.caption("Poids choisis sur Validation, pas sur Test.")
    with right:
        with st.container(border=True):
            st.subheader("Réduction PCA")
            st.metric("HOG : dimensions après PCA",engine.model["pca_hog"].n_components_)
            st.write("HOG initial : 8 100 dimensions")
            st.metric("Variance HOG conservée",f"{engine.model['explained_variance']:.2%}")
    with st.container(border=True):
        st.subheader("Résultats détaillés")
        table = metrics.rename(columns={"map":"mAP@K"}).copy()
        for col in ["precision","recall","mAP@K"]:
            table[col] = table[col].map(lambda x: f"{x:.2%}")
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.caption("Protocole : 150 requêtes Test contre 700 images Train. La recherche interactive utilise les 1 000 images.")
        st.download_button("Télécharger metrics.csv",metrics.to_csv(index=False),"metrics.csv","text/csv")
    with st.expander("Grid Search — meilleures combinaisons"):
        st.dataframe(weights_results.nlargest(10,"precision_at_5"),hide_index=True,use_container_width=True)

# PAGE — Analyse visuelle : réutiliser la dernière image importée dans Recherche.
def page_analysis():
    heading("Analyse visuelle", "Visualisez les traitements appliqués à votre image requête.", "layers")

    saved = st.session_state.get("analysis_image")
    if saved is None:
        st.info("Importez une image dans la page Recherche, puis revenez ici.")
        return

    raw, filename = saved
    try:
        with st.spinner("Analyse des caractéristiques..."):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / ("query" + Path(filename).suffix.lower())
                path.write_bytes(raw)
                original = load_image(path)
                processed = preprocess_image(path)
                features = extract_features(path)

            hsv, gray = processed["hsv"], processed["gray"]

            # Visualisation de la teinte : S et V sont fixés au maximum
            # uniquement pour l'affichage. L'histogramme utilise le HSV réel.
            hue_view = hsv.copy()
            hue_view[:, :, 1:] = 255
            hue_rgb = cv2.cvtColor(hue_view, cv2.COLOR_HSV2RGB)

            lbp_image = local_binary_pattern(
                gray, P=LBP_POINTS, R=LBP_RADIUS, method=LBP_METHOD
            )
            lbp_view = (lbp_image / (len(features["lbp"]) - 1) * 255).astype(np.uint8)

            _, hog_image = hog(
                gray, orientations=HOG_ORIENTATIONS,
                pixels_per_cell=HOG_PIXELS_PER_CELL,
                cells_per_block=HOG_CELLS_PER_BLOCK,
                block_norm=HOG_BLOCK_NORM, visualize=True, feature_vector=True
            )
            peak = float(hog_image.max())
            hog_view = (hog_image / peak * 255).astype(np.uint8) if peak > 0 else np.zeros_like(gray)

            # Utiliser exactement les transformations apprises du lot 2.
            blocks = transform_blocks(features, engine.model)
            fused = fuse_blocks(blocks, engine.model["weights"])[0]
    except Exception as error:
        st.error(f"Analyse impossible : {error}")
        return

    st.caption(f"Image requête : {filename}")
    with st.container(border=True):
        st.subheader("Prétraitement")
        a, b, c, d = st.columns(4)
        a.image(original, caption=f"Original · {original.shape[1]} × {original.shape[0]}", use_container_width=True)
        b.image(processed["rgb"], caption="RGB · 128 × 128", use_container_width=True)
        c.image(hue_rgb, caption="HSV · Teinte H en couleurs", use_container_width=True)
        d.image(gray, caption="GRAY · 128 × 128", use_container_width=True)

    st.subheader("Extraction des caractéristiques")
    a, b, c = st.columns(3, gap="medium")

    def histogram(values, color):
        df = pd.DataFrame({"Indice": np.arange(len(values)), "Fréquence": values})
        fig = px.bar(df, x="Indice", y="Fréquence", color_discrete_sequence=[color])
        fig.update_layout(xaxis_title=None, yaxis_title="Fréquence")
        chart(fig, 215)

    with a:
        with st.container(border=True):
            st.markdown("**HSV · Couleur**")
            st.image(hue_rgb, caption="Canal H (visualisation)", use_container_width=True)
            histogram(features["hsv"], "#4658f9")
            st.metric("Caractéristiques HSV", len(features["hsv"]))
            st.caption("Histogramme conjoint H, S, V, normalisé L1.")
    with b:
        with st.container(border=True):
            st.markdown("**LBP · Texture**")
            st.image(lbp_view, caption="Motifs LBP uniformes", use_container_width=True)
            histogram(features["lbp"], "#8a42ed")
            st.metric("Caractéristiques LBP", len(features["lbp"]))
            st.caption("Comparaison locale des pixels ; histogramme normalisé L1.")
    with c:
        with st.container(border=True):
            st.markdown("**HOG · Forme**")
            st.image(hog_view, caption="Orientations des gradients", use_container_width=True)
            frame = pd.DataFrame({"Indice": np.arange(len(features["hog"])), "Valeur": features["hog"]})
            fig = px.line(frame, x="Indice", y="Valeur", color_discrete_sequence=[PURPLE])
            fig.update_layout(xaxis_title=None, yaxis_title="Valeur")
            chart(fig, 215)
            st.metric("Caractéristiques HOG", len(features["hog"]))
            st.caption("Gradients et contours, normalisation par bloc L2-Hys.")

    with st.container(border=True):
        st.subheader("PCA et fusion pondérée")
        before = len(features["combined"])
        after = len(fused)
        pca = engine.model["pca_hog"]
        a, b, c = st.columns(3)
        a.metric("Dimensions initiales", f"{before:,}".replace(",", " "))
        b.metric("Dimensions finales", after)
        c.metric("Réduction", f"{1-after/before:.2%}")
        st.caption(f"PCA appliquée au HOG : {len(features['hog'])} → {pca.n_components_} composantes. "
                   f"Variance HOG conservée à l'apprentissage : {engine.model['explained_variance']:.2%}.")
        st.markdown("**Vecteur final de l'image requête**")
        frame = pd.DataFrame({"Indice": np.arange(after), "Valeur": fused})
        fig = px.line(frame, x="Indice", y="Valeur", color_discrete_sequence=[PURPLE])
        chart(fig, 240)

        st.markdown("**Poids appris sur Validation**")
        weights = engine.model["weights"]
        for name, col in zip(("hsv", "lbp", "hog"), st.columns(3)):
            col.metric(name.upper(), f"{weights[name]:.0%}")
            col.progress(float(weights[name]))
        st.caption("Le poids LBP peut être nul : sa signature est calculée mais ne contribue pas à la fusion si son poids vaut zéro.")


{"Recherche":page_search, "Dataset":page_dataset,
 "Analyse visuelle":page_analysis, "Évaluation":page_evaluation}[selected]()

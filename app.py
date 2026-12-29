import streamlit as st
import tensorflow as tf
import numpy as np
import hashlib
from PIL import Image
from pathlib import Path

# =========================================================
# DERMAAI PREMIUM — classification séparée de plusieurs photos
# Fichiers attendus à la racine :
#   app.py
#   cnn_dermatoscopie (1).keras
#   Tableau de bord futuriste DermaAI (1).png (facultatif)
# =========================================================

st.set_page_config(
    page_title="DermaAI | Medical AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "cnn_dermatoscopie (1).keras"
DASHBOARD_IMAGE_PATH = BASE_DIR / "Tableau de bord futuriste DermaAI (1).png"

IMAGE_SIZE = (128, 128)
THRESHOLD = 0.40

# ------------------------- STYLE -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root {
  --bg:#07111f; --surface:#101e31; --line:rgba(133,176,205,.17);
  --cyan:#54e0d0; --blue:#6da8ff; --text:#f3f7fc; --muted:#a9bbcf;
}
html,body,[class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {
  background:radial-gradient(ellipse at 85% 0%,rgba(48,112,190,.18),transparent 34%),
  radial-gradient(ellipse at 0% 35%,rgba(31,180,166,.10),transparent 30%),#07111f;
  color:var(--text);
}
[data-testid="stHeader"]{background:rgba(7,17,31,.78);}
[data-testid="stMainBlockContainer"]{max-width:1440px;padding-top:2rem;padding-bottom:2rem;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101e31,#0b1728);border-right:1px solid var(--line);}
h1,h2,h3,h4{color:var(--text)!important;font-family:'Manrope',sans-serif!important;letter-spacing:-.03em;}
p,li,label,.stMarkdown{color:var(--muted);}
.hero{padding:38px;border:1px solid rgba(84,224,208,.25);border-radius:25px;
background:radial-gradient(circle at 88% 20%,rgba(109,168,255,.24),transparent 28%),
linear-gradient(115deg,#142b43,#123b4b 55%,#124a50);margin-bottom:25px;}
.hero h1{color:white!important;font-size:clamp(2.8rem,6vw,4.5rem)!important;margin:0;}
.eyebrow,.section-kicker{color:var(--cyan);font-size:.72rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase;}
.panel,.result-card{background:linear-gradient(145deg,rgba(20,38,59,.97),rgba(14,31,49,.97));
border:1px solid var(--line);border-radius:19px;padding:22px;margin-bottom:12px;}
.panel-accent{border-left:3px solid var(--cyan);}
.stat-card{background:linear-gradient(145deg,#142a42,#102237);border:1px solid rgba(109,168,255,.19);
border-radius:17px;padding:20px;min-height:110px;}
.stat-value{color:var(--cyan);font:800 1.8rem 'Manrope',sans-serif;}
.stat-label{color:#b5c7d9;font-size:.88rem;margin-top:5px;}
.tag{display:inline-block;color:#9cf4e9;background:rgba(84,224,208,.09);border:1px solid rgba(84,224,208,.2);
border-radius:999px;padding:6px 11px;font-size:.75rem;font-weight:700;margin:4px;}
.sidebar-logo{background:linear-gradient(135deg,#18344e,#123b48);border:1px solid rgba(84,224,208,.24);
border-radius:17px;padding:17px;margin:4px 0 20px;}
.brand{color:white;font:800 1.6rem 'Manrope',sans-serif;}
.sub{color:#83e8df;font-size:.62rem;letter-spacing:.13em;font-weight:800;}
.nav-label{color:#7894ad;font-size:.67rem;font-weight:800;letter-spacing:.16em;margin:12px 0 8px 5px;}
.stButton>button{color:white!important;background:linear-gradient(110deg,#087f83,#176aa0)!important;
border:1px solid #54e0d0!important;border-radius:12px!important;font-weight:800!important;min-height:46px;}
.stButton>button:hover{background:linear-gradient(110deg,#12a99f,#2588c5)!important;}
[data-testid="stFileUploader"]{background:rgba(18,36,56,.8);border:1px dashed rgba(84,224,208,.48);border-radius:17px;padding:12px;}
[data-testid="stFileUploader"],[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] section,[data-testid="stFileUploader"] small,
[data-testid="stFileUploaderDropzoneInstructions"] span{color:#f3f7fc!important;}
[data-testid="stFileUploader"] button{color:white!important;background:#176a78!important;border:1px solid #54e0d0!important;}
[data-testid="stMetric"]{background:linear-gradient(145deg,#142a42,#102237);border:1px solid var(--line);border-radius:15px;padding:15px;}
[data-testid="stMetricLabel"]{color:#afc1d3!important;}
[data-testid="stMetricValue"]{color:var(--cyan)!important;}
.caption-note,[data-testid="stCaptionContainer"]{color:#819bb2!important;}
hr{border-color:var(--line);} footer{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ------------------------- MODÈLE & OUTILS -------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

@st.cache_resource
def load_dashboard():
    if not DASHBOARD_IMAGE_PATH.exists():
        return None
    return Image.open(DASHBOARD_IMAGE_PATH).convert("RGB")

def section_header(kicker, title, description=None):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    if description:
        st.write(description)

def split_composite(image, orientation):
    """Découpe une image composée en deux photos indépendantes."""
    width, height = image.size
    if orientation == "Côte à côte (gauche / droite)":
        middle = width // 2
        return image.crop((0, 0, middle, height)), image.crop((middle, 0, width, height))
    middle = height // 2
    return image.crop((0, 0, width, middle)), image.crop((0, middle, width, height))

def predict_one(model, image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=0)
    return float(model.predict(array, verbose=0).reshape(-1)[0])

def show_prediction(title, image, score):
    predicted_class = 1 if score >= THRESHOLD else 0
    with st.container():
        st.markdown(f'<div class="section-kicker">{title}</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        a, b = st.columns(2)
        a.metric("Score de sortie", f"{score * 100:.2f} %")
        b.metric("Classe prédite", f"Classe {predicted_class}")

        if predicted_class == 1:
            st.warning("Classe 1 — catégories regroupées :")
            st.markdown("""
            <div class="panel">
              <b style="color:#f3f7fc">MEL</b> — mélanome<br>
              <b style="color:#f3f7fc">BCC</b> — carcinome basocellulaire<br>
              <b style="color:#f3f7fc">AKIEC</b> — kératoses actiniques et carcinomes intraépidermiques
            </div>""", unsafe_allow_html=True)
        else:
            st.success("Classe 0 — catégories regroupées :")
            st.markdown("""
            <div class="panel">
              <b style="color:#f3f7fc">NV</b> — nævus mélanocytaires<br>
              <b style="color:#f3f7fc">BKL</b> — lésions kératosiques bénignes<br>
              <b style="color:#f3f7fc">DF</b> — dermatofibrome<br>
              <b style="color:#f3f7fc">VASC</b> — lésions vasculaires
            </div>""", unsafe_allow_html=True)
        st.caption(f"Seuil appliqué : {THRESHOLD:.2f}. Le score est une sortie du modèle, pas une probabilité médicale validée.")

# ------------------------- NAVIGATION -------------------------
PAGES = ["Accueil", "Présentation du CNN", "Résultats expérimentaux", "Tester plusieurs photos"]
if "page" not in st.session_state:
    st.session_state.page = "Accueil"

with st.sidebar:
    st.markdown('<div class="sidebar-logo"><div class="brand">🔬 DermaAI</div><div class="sub">MEDICAL INTELLIGENCE PLATFORM</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-label">ESPACE DE TRAVAIL</div>', unsafe_allow_html=True)
    for page in PAGES:
        active = st.session_state.page == page
        if st.button(("● " if active else "○ ") + page, key="nav_" + page, use_container_width=True):
            st.session_state.page = page
            st.rerun()
    st.markdown("---")
    st.caption("Dataset · HAM10000")
    st.caption("Architecture · CNN")
    st.caption("Tâche · Classification binaire")
    st.caption("DERMAAI PREMIUM · 2026")

# ------------------------- ACCUEIL -------------------------
if st.session_state.page == "Accueil":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">Deep Learning • Medical Imaging</div>
      <h1>DermaAI</h1>
      <h3>Intelligence artificielle et dermatoscopie</h3>
      <p>Plateforme académique consacrée à l'étude des CNN appliqués aux images dermatoscopiques.</p>
      <span class="tag">HAM10000</span><span class="tag">CNN</span><span class="tag">Recherche académique</span>
    </div>""", unsafe_allow_html=True)
    left, right = st.columns([1, 1])
    with left:
        st.markdown('<div class="panel panel-accent"><div class="section-kicker">OBJECTIF</div><h3>Du prétraitement à l’évaluation</h3><p>Étudier la préparation des images, l’apprentissage profond et la classification binaire.</p></div>', unsafe_allow_html=True)
    with right:
        dashboard = load_dashboard()
        if dashboard:
            st.image(dashboard, caption="Illustration du tableau de bord", use_container_width=True)
        else:
            st.info("Ajoute le PNG du tableau de bord dans le dépôt pour l'afficher.")
    cols = st.columns(3)
    for col, value, label in zip(cols, ["10 015", "07", "CNN"], ["Images du dataset original", "Catégories originales", "Modèle de Deep Learning"]):
        col.markdown(f'<div class="stat-card"><div class="stat-value">{value}</div><div class="stat-label">{label}</div></div>', unsafe_allow_html=True)
    st.info("Projet académique uniquement : les prédictions ne constituent pas un diagnostic médical.")

# ------------------------- PRÉSENTATION CNN -------------------------
elif st.session_state.page == "Présentation du CNN":
    section_header("MODÈLE & MÉTHODOLOGIE", "Architecture du CNN", "Le réseau apprend des caractéristiques visuelles à partir des images.")
    steps = [
        ("01", "Entrée", "Image RGB redimensionnée en 128 × 128 pixels"),
        ("02", "Extraction", "Convolutions 2D avec 32, 64 puis 128 filtres"),
        ("03", "Stabilisation", "Batch Normalization, ReLU et MaxPooling"),
        ("04", "Régularisation", "Global Average Pooling et Dropout"),
        ("05", "Classification", "Couche Dense puis sortie Sigmoid")
    ]
    for number, title, detail in steps:
        st.markdown(f'<div class="panel"><b style="color:#54e0d0">{number}</b>　<b style="color:white">{title}</b><p>{detail}</p></div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    a.markdown('<div class="panel"><h3>Classe 0</h3><p>NV, BKL, DF, VASC</p></div>', unsafe_allow_html=True)
    b.markdown('<div class="panel"><h3>Classe 1</h3><p>MEL, BCC, AKIEC</p></div>', unsafe_allow_html=True)

# ------------------------- RÉSULTATS -------------------------
elif st.session_state.page == "Résultats expérimentaux":
    section_header("ÉVALUATION", "Résultats expérimentaux", "Performances rapportées sur le jeu de test du deuxième modèle CNN.")
    a, b, c = st.columns(3)
    a.metric("Accuracy", "79,95 %")
    b.metric("F1-score macro", "0,69")
    c.metric("Recall — classe 1", "52 %")
    st.markdown("""
    | Classe réelle | Prédit : classe 0 | Prédit : classe 1 |
    |:--|--:|--:|
    | Classe 0 | **592** | 89 |
    | Classe 1 | 82 | **90** |
    """)
    st.warning("Ces résultats sont expérimentaux et ne démontrent pas une aptitude au diagnostic médical.")

# ------------------------- TEST DE PLUSIEURS PHOTOS -------------------------
elif st.session_state.page == "Tester plusieurs photos":
    section_header(
        "ESPACE DE TEST",
        "Analyser plusieurs photos séparément",
        "Importe une seule image qui contient une grille de photos. Chaque case sera découpée puis envoyée individuellement au CNN."
    )

    st.markdown("""
    <div class="panel panel-accent">
      <div class="section-kicker">IMPORTER UNE GRILLE DE PHOTOS</div>
      <h3>Une image composée de plusieurs photos</h3>
      <p>Exemple : pour une grille de 4 lignes et 3 colonnes, l'application découpe automatiquement 12 cases. Tu peux modifier le nombre de lignes et de colonnes selon ton image.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Importer l'image contenant la grille",
        type=["jpg", "jpeg", "png"],
        key="dermaai_grid_upload"
    )

    c1, c2 = st.columns(2)
    with c1:
        rows = st.number_input("Nombre de lignes", min_value=1, max_value=10, value=4, step=1)
    with c2:
        cols = st.number_input("Nombre de colonnes", min_value=1, max_value=10, value=3, step=1)

    if uploaded_file is not None:
        try:
            image_bytes = uploaded_file.getvalue()
            composite = Image.open(uploaded_file).convert("RGB")
            width, height = composite.size
            rows, cols = int(rows), int(cols)

            # Découpage régulier, en conservant tous les pixels malgré les arrondis.
            tiles = []
            for row in range(rows):
                for col in range(cols):
                    left = round(col * width / cols)
                    right = round((col + 1) * width / cols)
                    top = round(row * height / rows)
                    bottom = round((row + 1) * height / rows)
                    tiles.append(composite.crop((left, top, right, bottom)))

            signature = hashlib.md5(
                image_bytes + f"{rows}x{cols}".encode("utf-8")
            ).hexdigest()

            st.markdown('<div class="section-kicker">IMAGE ORIGINALE</div>', unsafe_allow_html=True)
            st.image(composite, caption=f"Grille importée · {rows} lignes × {cols} colonnes · {len(tiles)} photos", use_container_width=True)

            st.markdown('<div class="section-kicker">APERÇU DES PHOTOS DÉCOUPÉES</div>', unsafe_allow_html=True)
            st.caption("Vérifie que chaque case contient bien une seule photo avant de lancer les prédictions.")

            preview_columns = st.columns(min(cols, 4), gap="small")
            for index, tile in enumerate(tiles):
                with preview_columns[index % len(preview_columns)]:
                    st.image(tile, caption=f"Photo {index + 1}", use_container_width=True)

            too_small = any(min(tile.size) < 20 for tile in tiles)
            if too_small:
                st.error("Certaines cases sont trop petites. Importe une image de meilleure résolution ou réduis le nombre de lignes/colonnes.")
            else:
                if st.button("Lancer les prédictions pour toutes les photos", type="primary", use_container_width=True):
                    try:
                        with st.spinner(f"Analyse des {len(tiles)} photos par le CNN..."):
                            model = load_model()
                            if model is None:
                                st.error("Modèle introuvable. Vérifie que 'cnn_dermatoscopie (1).keras' est à côté de app.py.")
                                st.session_state.pop("grid_photo_results", None)
                            else:
                                scores = [predict_one(model, tile) for tile in tiles]
                                st.session_state["grid_photo_results"] = {
                                    "signature": signature,
                                    "scores": scores
                                }
                    except Exception as error:
                        st.error("Une erreur est survenue pendant les prédictions.")
                        st.code(str(error))

                results = st.session_state.get("grid_photo_results")
                if results and results.get("signature") == signature:
                    st.markdown("---")
                    st.markdown('<div class="section-kicker">RÉSULTATS INDÉPENDANTS</div>', unsafe_allow_html=True)
                    st.write("Chaque photo a été traitée séparément par le même modèle.")

                    result_cols = st.columns(min(cols, 3), gap="medium")
                    for index, (tile, score) in enumerate(zip(tiles, results["scores"])):
                        with result_cols[index % len(result_cols)]:
                            predicted_class = 1 if score >= THRESHOLD else 0
                            st.markdown('<div class="result-card">', unsafe_allow_html=True)
                            st.image(tile, caption=f"Photo {index + 1}", use_container_width=True)
                            st.metric("Score de sortie", f"{score * 100:.2f} %")
                            st.metric("Classe prédite", f"Classe {predicted_class}")
                            if predicted_class == 1:
                                st.warning("Classe 1 · MEL / BCC / AKIEC")
                            else:
                                st.success("Classe 0 · NV / BKL / DF / VASC")
                            st.markdown('</div>', unsafe_allow_html=True)

                    # Tableau récapitulatif facile à consulter.
                    st.markdown("#### Récapitulatif")
                    summary_rows = []
                    for index, score in enumerate(results["scores"]):
                        pred = 1 if score >= THRESHOLD else 0
                        summary_rows.append({
                            "Photo": index + 1,
                            "Score du modèle": f"{score * 100:.2f} %",
                            "Classe prédite": f"Classe {pred}"
                        })
                    st.dataframe(summary_rows, use_container_width=True, hide_index=True)
                    st.success(f"Les {len(tiles)} photos ont été envoyées séparément au modèle.")
        except Exception as error:
            st.error("Impossible de lire ou de découper cette image.")
            st.code(str(error))

    st.info(
        "Le découpage suppose une grille régulière : toutes les cases ont la même taille, "
        "sans marges, séparations épaisses ni légendes intégrées. Si ton montage contient des espaces "
        "ou des photos de tailles différentes, l'aperçu peut couper les photos au mauvais endroit."
    )
    st.warning(
        "Prototype académique uniquement. Le CNN renvoie une classe binaire par photo : "
        "classe 0 (NV, BKL, DF, VASC) ou classe 1 (MEL, BCC, AKIEC). "
        "Le score n'est pas une probabilité médicale validée et le résultat ne constitue pas un diagnostic."
    )

# ------------------------- PIED DE PAGE -------------------------
st.markdown("---")
st.markdown("""
<div style="text-align:center;padding:12px 0 4px">
  <div style="color:#dceaf5;font-weight:800;letter-spacing:.04em">🔬 DERMAAI PREMIUM</div>
  <div style="color:#819bb2;font-size:.78rem">Medical Artificial Intelligence · Projet académique de Deep Learning</div>
</div>
""", unsafe_allow_html=True)

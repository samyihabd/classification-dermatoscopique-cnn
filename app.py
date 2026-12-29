import streamlit as st
import tensorflow as tf
import numpy as np
import hashlib
from PIL import Image
from pathlib import Path

# =========================================================
# DERMAAI PREMIUM — interface académique
# Fichiers attendus à la racine du dépôt :
#   app.py
#   cnn_dermatoscopie (1).keras
#   Tableau de bord futuriste DermaAI (1).png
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

# ------------------------- THEME -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --bg: #07111f;
    --surface: #101e31;
    --surface2: #14263b;
    --line: rgba(133, 176, 205, .17);
    --cyan: #54e0d0;
    --blue: #6da8ff;
    --text: #f3f7fc;
    --muted: #a9bbcf;
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background:
      radial-gradient(ellipse at 85% 0%, rgba(48, 112, 190, .18), transparent 34%),
      radial-gradient(ellipse at 0% 35%, rgba(31, 180, 166, .10), transparent 30%),
      #07111f;
    color: var(--text);
}
[data-testid="stHeader"] {
    background: rgba(7, 17, 31, .78);
}
[data-testid="stMainBlockContainer"] {
    max-width: 1440px;
    padding-top: 2rem;
    padding-bottom: 2rem;
    animation: pageIn .18s ease-out both;
}
@keyframes pageIn {
    from { opacity: .72; transform: translateY(5px); }
    to { opacity: 1; transform: translateY(0); }
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101e31 0%, #0b1728 100%);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child {
    padding: 1.3rem .9rem;
}
h1, h2, h3, h4 {
    color: var(--text) !important;
    font-family: 'Manrope', sans-serif !important;
    letter-spacing: -.035em;
}
p, li, label, .stMarkdown {
    color: var(--muted);
}
h1 { font-size: clamp(2rem, 4vw, 3.2rem) !important; }
h2 { font-size: clamp(1.45rem, 2.5vw, 2rem) !important; }
.hero {
    position: relative;
    overflow: hidden;
    padding: 42px 42px;
    border: 1px solid rgba(84,224,208,.25);
    border-radius: 26px;
    background:
      radial-gradient(circle at 88% 20%, rgba(109,168,255,.24), transparent 28%),
      linear-gradient(115deg, #142b43 0%, #123b4b 55%, #124a50 100%);
    box-shadow: 0 22px 65px rgba(0,0,0,.24);
    margin-bottom: 28px;
}
.hero:after {
    content: "";
    position: absolute;
    width: 230px; height: 230px;
    right: -85px; bottom: -135px;
    border: 1px solid rgba(84,224,208,.28);
    border-radius: 50%;
    box-shadow: 0 0 0 24px rgba(84,224,208,.035), 0 0 0 50px rgba(84,224,208,.025);
}
.eyebrow {
    color: #77eee0;
    font-size: .72rem;
    font-weight: 800;
    letter-spacing: .19em;
    text-transform: uppercase;
    margin-bottom: 12px;
}
.hero h1 {
    color: #fff !important;
    font-size: clamp(2.8rem, 6vw, 4.7rem) !important;
    line-height: 1.02;
    margin: 0 0 10px 0;
}
.hero .lead {
    color: #e4f7fb;
    font-size: 1.12rem;
    font-weight: 600;
    margin-bottom: 8px;
}
.hero .desc {
    color: #bdd4e0;
    font-size: .98rem;
    max-width: 720px;
    margin: 0;
}
.section-kicker {
    color: var(--cyan);
    text-transform: uppercase;
    letter-spacing: .16em;
    font-size: .7rem;
    font-weight: 800;
}
.panel {
    background: linear-gradient(145deg, rgba(20,38,59,.96), rgba(14,31,49,.96));
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 23px 24px;
    box-shadow: 0 12px 32px rgba(0,0,0,.13);
}
.panel-accent {
    border-left: 3px solid var(--cyan);
}
.stat-card {
    background: linear-gradient(145deg, #142a42, #102237);
    border: 1px solid rgba(109,168,255,.19);
    border-radius: 19px;
    padding: 22px 23px;
    min-height: 132px;
    box-shadow: 0 12px 30px rgba(0,0,0,.14);
}
.stat-value {
    color: var(--cyan);
    font: 800 2rem 'Manrope', sans-serif;
    letter-spacing: -.04em;
}
.stat-label {
    color: #b5c7d9;
    font-size: .88rem;
    margin-top: 6px;
}
.tag {
    display: inline-block;
    color: #9cf4e9;
    background: rgba(84,224,208,.09);
    border: 1px solid rgba(84,224,208,.2);
    border-radius: 999px;
    padding: 6px 11px;
    font-size: .75rem;
    font-weight: 700;
    margin: 4px 5px 4px 0;
}
.sidebar-logo {
    background: linear-gradient(135deg, #18344e, #123b48);
    border: 1px solid rgba(84,224,208,.24);
    border-radius: 18px;
    padding: 18px 15px;
    margin: 4px 0 22px 0;
}
.sidebar-logo .brand {
    color: white;
    font: 800 1.65rem 'Manrope', sans-serif;
    letter-spacing: -.05em;
}
.sidebar-logo .sub {
    color: #83e8df;
    font-size: .61rem;
    letter-spacing: .13em;
    font-weight: 800;
    margin-top: 3px;
}
.nav-label {
    color: #7894ad;
    font-size: .67rem;
    font-weight: 800;
    letter-spacing: .16em;
    margin: 12px 0 8px 5px;
}
.stButton > button {
    border-radius: 12px;
    border: 1px solid rgba(125,163,194,.18);
    background: rgba(20,38,59,.78);
    color: #c5d5e4;
    font-weight: 650;
    padding: .66rem .85rem;
    transition: background .12s ease, border-color .12s ease, transform .12s ease;
}
.stButton > button:hover {
    color: #fff;
    border-color: rgba(84,224,208,.55);
    background: rgba(35,85,99,.72);
    transform: translateY(-1px);
}
div.stButton > button[kind="primary"] {
    color: #071b25;
    background: linear-gradient(110deg, #64e7d5, #77b9ff);
    border: 0;
    font-weight: 800;
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #142a42, #102237);
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 17px 19px;
}
[data-testid="stMetricLabel"] { color: #afc1d3 !important; }
[data-testid="stMetricValue"] { color: var(--cyan) !important; }
[data-testid="stFileUploader"] {
    background: rgba(18,36,56,.8);
    border: 1px dashed rgba(84,224,208,.48);
    border-radius: 18px;
    padding: 14px;
}
.stProgress > div > div > div {
    background: linear-gradient(90deg, #54e0d0, #6da8ff);
}
[data-testid="stAlert"] { border-radius: 15px; }
hr { border-color: var(--line); }
.caption-note, [data-testid="stCaptionContainer"] {
    color: #819bb2 !important;
}
footer { visibility: hidden; }

/* CORRECTION : lisibilité des boutons et du téléversement */
.stButton > button {
    color: #FFFFFF !important;
    background: linear-gradient(110deg, #087F83, #176AA0) !important;
    border: 1px solid #54E0D0 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    font-weight: 800 !important;
    min-height: 48px !important;
    opacity: 1 !important;
}
.stButton > button p,
.stButton > button span,
.stButton > button div {
    color: #FFFFFF !important;
}
.stButton > button:hover {
    color: #FFFFFF !important;
    background: linear-gradient(110deg, #12A99F, #2588C5) !important;
    border-color: #8FFFF0 !important;
}
[data-testid="stFileUploader"],
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: #F3F7FC !important;
}
[data-testid="stFileUploader"] button {
    color: #FFFFFF !important;
    background: #176A78 !important;
    border: 1px solid #54E0D0 !important;
}
</style>
""", unsafe_allow_html=True)

# ------------------------- DATA -------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

@st.cache_resource
def load_dashboard_panels():
    if not DASHBOARD_IMAGE_PATH.exists():
        return None
    source = Image.open(DASHBOARD_IMAGE_PATH).convert("RGB")
    width, height = source.size
    mid_x, mid_y = width // 2, height // 2
    return {
        "Accueil": source.crop((0, 0, mid_x, mid_y)),
        "Présentation du CNN": source.crop((mid_x, 0, width, mid_y)),
        "Résultats expérimentaux": source.crop((0, mid_y, mid_x, height)),
        "Tester une image": source.crop((mid_x, mid_y, width, height)),
    }

def show_visual(page, caption):
    panels = load_dashboard_panels()
    if panels and page in panels:
        st.image(panels[page], caption=caption, use_container_width=True)
    else:
        st.caption("Illustration facultative : ajoute le fichier PNG indiqué dans le dépôt GitHub pour l'afficher.")

def section_header(kicker, title, description=None):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    if description:
        st.write(description)

# ------------------------- NAVIGATION -------------------------
PAGES = [
    ("⌂", "Accueil"),
    ("◈", "Présentation du CNN"),
    ("▥", "Résultats expérimentaux"),
    ("◎", "Tester une image")
]

if "page" not in st.session_state:
    st.session_state.page = "Accueil"

with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
      <div class="brand">🔬 DermaAI</div>
      <div class="sub">MEDICAL INTELLIGENCE PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="nav-label">ESPACE DE TRAVAIL</div>', unsafe_allow_html=True)

    for icon, page_name in PAGES:
        is_active = st.session_state.page == page_name
        if st.button(
            f"{icon}   {page_name}",
            key=f"nav_{page_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True
        ):
            if not is_active:
                st.session_state.page = page_name
                st.rerun()

    st.markdown("---")
    st.markdown('<div class="nav-label">À PROPOS</div>', unsafe_allow_html=True)
    st.caption("Dataset  ·  HAM10000")
    st.caption("Architecture  ·  CNN")
    st.caption("Tâche  ·  Classification binaire")
    st.markdown("---")
    st.caption("DERMAAI PREMIUM  ·  2026")

# ------------------------- ACCUEIL -------------------------
if st.session_state.page == "Accueil":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">Deep Learning&nbsp;&nbsp;•&nbsp;&nbsp;Medical Imaging</div>
      <h1>DermaAI</h1>
      <div class="lead">Intelligence artificielle et dermatoscopie</div>
      <p class="desc">Une plateforme académique dédiée à l'étude des réseaux de neurones convolutifs appliqués aux images dermatoscopiques.</p>
      <div style="margin-top:18px">
        <span class="tag">HAM10000</span><span class="tag">Convolutional Neural Network</span><span class="tag">Recherche académique</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.05, .95], gap="large")
    with left:
        st.markdown('<div class="section-kicker">BIENVENUE SUR LA PLATEFORME</div>', unsafe_allow_html=True)
        st.header("Explorer l'IA appliquée à l'imagerie cutanée")
        st.write("DermaAI est un projet académique consacré à la classification binaire d'images dermatoscopiques à l'aide des réseaux de neurones convolutifs.")
        st.markdown("""
        <div class="panel panel-accent">
          <div class="section-kicker">OBJECTIF DU PROJET</div>
          <h3 style="margin:8px 0">Du prétraitement à l'évaluation</h3>
          <p style="margin:0">Explorer la préparation des images, l'apprentissage profond et l'évaluation expérimentale d'un modèle CNN.</p>
        </div>
        """, unsafe_allow_html=True)
    with right:
        show_visual("Accueil", "Illustration — intelligence artificielle médicale")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">LE PROJET EN CHIFFRES</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown('<div class="stat-card"><div class="stat-value">10 015</div><div class="stat-label">Images dans le dataset original</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="stat-card"><div class="stat-value">07</div><div class="stat-label">Catégories originales</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="stat-card"><div class="stat-value">CNN</div><div class="stat-label">Modèle de Deep Learning</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
      <div class="section-kicker">À PROPOS</div>
      <h3>Un projet expérimental autour de HAM10000</h3>
      <p>Le projet utilise le dataset HAM10000 pour entraîner et évaluer un modèle CNN dans le cadre d'une tâche de classification en deux classes.</p>
      <p style="margin-bottom:0"><b style="color:#f3f7fc">Cadre académique :</b> les résultats et prédictions du modèle ne constituent pas un diagnostic médical.</p>
    </div>
    """, unsafe_allow_html=True)

# ------------------------- CNN -------------------------
elif st.session_state.page == "Présentation du CNN":
    section_header("MODÈLE & MÉTHODOLOGIE", "Architecture du CNN",
                   "Le réseau convolutif apprend des caractéristiques visuelles à partir des images d'entrée.")
    show_visual("Présentation du CNN", "Illustration — réseau neuronal et architecture CNN")

    st.markdown('<div class="section-kicker">PIPELINE DU MODÈLE</div>', unsafe_allow_html=True)
    steps = [
        ("01", "Entrée", "Image RGB de 128 × 128 pixels"),
        ("02", "Extraction", "Convolutions 2D avec 32, 64 puis 128 filtres"),
        ("03", "Stabilisation", "Batch Normalization, ReLU et MaxPooling"),
        ("04", "Régularisation", "Global Average Pooling et Dropout"),
        ("05", "Classification", "Couche Dense de 64 neurones puis sortie Sigmoid")
    ]
    for number, title, detail in steps:
        st.markdown(f"""
        <div class="panel" style="padding:15px 20px; margin-bottom:10px; display:flex; gap:18px; align-items:center">
          <div style="font:800 1.2rem Manrope; color:#54e0d0; min-width:36px">{number}</div>
          <div><b style="color:#f3f7fc">{title}</b><div style="color:#a9bbcf; font-size:.9rem">{detail}</div></div>
        </div>
        """, unsafe_allow_html=True)

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("""
        <div class="panel">
          <div class="section-kicker">PRÉTRAITEMENT</div>
          <h3>Préparation des images</h3>
          <ul>
            <li>Redimensionnement en 128 × 128 pixels.</li>
            <li>Conversion en trois canaux RGB.</li>
            <li>Normalisation des pixels entre 0 et 1.</li>
            <li>Augmentation des données pendant l'entraînement.</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)
    with b:
        st.markdown("""
        <div class="panel">
          <div class="section-kicker">TÂCHE BINAIRE</div>
          <h3>Regroupement des catégories</h3>
          <p><b style="color:#54e0d0">Classe 0 :</b> nv, bkl, df, vasc.</p>
          <p style="margin-bottom:0"><b style="color:#6da8ff">Classe 1 :</b> mel, bcc, akiec.</p>
        </div>
        """, unsafe_allow_html=True)

# ------------------------- RÉSULTATS -------------------------
elif st.session_state.page == "Résultats expérimentaux":
    section_header("ÉVALUATION", "Résultats expérimentaux",
                   "Performances rapportées sur le jeu de test du deuxième modèle CNN.")
    show_visual("Résultats expérimentaux", "Illustration — analyse des performances")

    c1, c2, c3 = st.columns(3, gap="medium")
    c1.metric("Accuracy", "79,95 %")
    c2.metric("F1-score macro", "0,69")
    c3.metric("Recall — classe 1", "52 %")

    st.markdown('<div class="section-kicker">INDICATEURS</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3, gap="medium")
    with p1:
        st.markdown('<div class="panel"><b style="color:#f3f7fc">Accuracy</b><h2 style="color:#54e0d0 !important">79,95 %</h2><p>Proportion totale de prédictions correctes.</p></div>', unsafe_allow_html=True)
        st.progress(0.7995)
    with p2:
        st.markdown('<div class="panel"><b style="color:#f3f7fc">F1-score macro</b><h2 style="color:#54e0d0 !important">0,69</h2><p>Moyenne non pondérée des F1-scores des classes.</p></div>', unsafe_allow_html=True)
        st.progress(0.69)
    with p3:
        st.markdown('<div class="panel"><b style="color:#f3f7fc">Recall classe 1</b><h2 style="color:#54e0d0 !important">52 %</h2><p>Part des exemples de classe 1 correctement retrouvés.</p></div>', unsafe_allow_html=True)
        st.progress(0.52)

    st.markdown('<div class="section-kicker">MATRICE DE CONFUSION</div>', unsafe_allow_html=True)
    st.markdown("""
    | Classe réelle | Prédit : classe 0 | Prédit : classe 1 |
    |:--|--:|--:|
    | Classe 0 | **592** | 89 |
    | Classe 1 | 82 | **90** |
    """)
    st.warning("Ces résultats sont expérimentaux. Ils ne démontrent pas une aptitude au diagnostic médical et ne doivent pas être utilisés pour prendre une décision de santé.")

# ------------------------- TEST IMAGE -------------------------
elif st.session_state.page == "Tester une image":
    section_header(
        "ESPACE DE TEST",
        "Tester une image",
        "Importe une image pour afficher le score, la classe prédite et les catégories regroupées dans cette classe."
    )
    show_visual(
        "Tester une image",
        "Illustration — imagerie dermatoscopique et intelligence artificielle"
    )

    st.markdown("""
    <div class="panel panel-accent">
      <div class="section-kicker">IMPORTATION</div>
      <h3>Ajouter une image dermatoscopique</h3>
      <p style="margin-bottom:0">Formats acceptés : JPG, JPEG et PNG. L'image est redimensionnée avant son passage dans le modèle.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choisir une image",
        type=["jpg", "jpeg", "png"],
        key="dermaai_image_upload"
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image_signature = hashlib.md5(image_bytes).hexdigest()

        # Supprime l'ancien résultat si l'utilisateur choisit une autre image.
        previous_signature = st.session_state.get("dermaai_result_signature")
        if previous_signature != image_signature:
            st.session_state.pop("dermaai_prediction", None)
            st.session_state.pop("dermaai_result_signature", None)

        image = Image.open(uploaded_file).convert("RGB")
        preview_col, action_col = st.columns([1, 1], gap="large")

        with preview_col:
            st.image(image, caption="Image importée", use_container_width=True)

        with action_col:
            st.markdown("""
            <div class="panel">
              <div class="section-kicker">ANALYSE DU MODÈLE</div>
              <h3>Prédiction expérimentale</h3>
              <p>Le modèle calcule un score de sortie. Le seuil configuré détermine ensuite la classe affichée.</p>
            </div>
            """, unsafe_allow_html=True)

            run_prediction = st.button(
                "Lancer la prédiction",
                type="primary",
                use_container_width=True
            )

            if run_prediction:
                try:
                    with st.spinner("Exécution du modèle..."):
                        model = load_model()

                        if model is None:
                            st.error(
                                "Modèle introuvable. Vérifie que "
                                "'cnn_dermatoscopie (1).keras' est à côté de app.py."
                            )
                            st.session_state.pop("dermaai_prediction", None)
                            st.session_state.pop("dermaai_result_signature", None)
                        else:
                            resized = image.resize(IMAGE_SIZE)
                            array = np.asarray(resized, dtype=np.float32) / 255.0
                            array = np.expand_dims(array, axis=0)
                            prediction = float(
                                model.predict(array, verbose=0).reshape(-1)[0]
                            )

                            st.session_state["dermaai_prediction"] = prediction
                            st.session_state["dermaai_result_signature"] = image_signature

                except Exception as error:
                    st.error("Une erreur est survenue pendant la prédiction.")
                    st.code(str(error))

        # Résultat affiché en pleine largeur et conservé après le rerun Streamlit.
        if (
            st.session_state.get("dermaai_result_signature") == image_signature
            and "dermaai_prediction" in st.session_state
        ):
            prediction = st.session_state["dermaai_prediction"]

            st.markdown("---")
            st.markdown('<div class="section-kicker">RÉSULTAT DU MODÈLE</div>', unsafe_allow_html=True)
            st.subheader("Prédiction expérimentale")

            score_col, class_col, threshold_col = st.columns(3, gap="medium")
            with score_col:
                st.metric(
                    "Score de sortie du modèle",
                    f"{prediction * 100:.2f} %"
                )
            with class_col:
                predicted_class = 1 if prediction >= THRESHOLD else 0
                st.metric("Classe prédite", f"Classe {predicted_class}")
            with threshold_col:
                st.metric("Seuil expérimental", f"{THRESHOLD:.2f}")

            if predicted_class == 1:
                st.warning("Classe prédite : classe 1")
                st.markdown("""
                <div class="panel">
                  <div class="section-kicker">CATÉGORIES ASSOCIÉES — CLASSE 1</div>
                  <p><b style="color:#f3f7fc">MEL</b> — mélanome</p>
                  <p><b style="color:#f3f7fc">BCC</b> — carcinome basocellulaire</p>
                  <p style="margin-bottom:0"><b style="color:#f3f7fc">AKIEC</b> — kératoses actiniques et carcinomes intraépidermiques</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.success("Classe prédite : classe 0")
                st.markdown("""
                <div class="panel">
                  <div class="section-kicker">CATÉGORIES ASSOCIÉES — CLASSE 0</div>
                  <p><b style="color:#f3f7fc">NV</b> — nævus mélanocytaires</p>
                  <p><b style="color:#f3f7fc">BKL</b> — lésions kératosiques bénignes</p>
                  <p><b style="color:#f3f7fc">DF</b> — dermatofibrome</p>
                  <p style="margin-bottom:0"><b style="color:#f3f7fc">VASC</b> — lésions vasculaires</p>
                </div>
                """, unsafe_allow_html=True)

            st.caption(
                f"Seuil expérimental utilisé : {THRESHOLD:.2f}. "
                "Les catégories indiquent uniquement le regroupement défini pour ce projet."
            )

    st.info(
        "Prototype académique uniquement : le score du modèle n'est pas une "
        "probabilité médicale validée et la prédiction ne constitue pas un diagnostic."
    )

# ------------------------- FOOTER -------------------------
st.markdown("---")
st.markdown("""
<div style="text-align:center; padding:12px 0 4px 0">
  <div style="color:#dceaf5; font-weight:800; letter-spacing:.04em">🔬 DERMAAI PREMIUM</div>
  <div style="color:#819bb2; font-size:.78rem">Medical Artificial Intelligence · Projet académique de Deep Learning</div>
</div>
""", unsafe_allow_html=True)

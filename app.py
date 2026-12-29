import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================
st.set_page_config(
    page_title="DermaAI | Medical AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "cnn_dermatoscopie (1).keras"

# Nom exact du fichier image actuellement téléversé sur GitHub
DASHBOARD_IMAGE_PATH = BASE_DIR / "Tableau de bord futuriste DermaAI (1).png"

IMAGE_SIZE = (128, 128)
THRESHOLD = 0.40

# ==================================================
# 2. DESIGN + ANIMATIONS
# ==================================================
st.markdown("""
<style>
:root {
    --bg: #071522;
    --panel: #0D2232;
    --panel2: #102C3D;
    --line: #1D5260;
    --cyan: #35D8CC;
    --text: #F1FAFC;
    --muted: #AFC7D1;
}
.stApp {
    background:
      radial-gradient(circle at 80% 0%, rgba(14,139,145,.13), transparent 28%),
      linear-gradient(145deg, #071522, #091B2A 55%, #071522);
    color: var(--text);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C2030, #091A28);
    border-right: 1px solid #1B4655;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
h1, h2, h3 { color: var(--text) !important; font-weight: 750 !important; }
p, label, li { color: var(--muted); }
[data-testid="stMainBlockContainer"] {
    animation: pageEnter .48s cubic-bezier(.2,.75,.25,1) both;
}
@keyframes pageEnter {
    from { opacity: 0; transform: translateY(17px); filter: blur(2px); }
    to   { opacity: 1; transform: translateY(0); filter: blur(0); }
}
.hero {
    background: linear-gradient(120deg, rgba(16,58,73,.96), rgba(8,127,131,.90));
    border: 1px solid #238D91;
    border-radius: 24px;
    padding: 35px 30px;
    text-align: left;
    margin: 8px 0 26px 0;
    box-shadow: 0 14px 42px rgba(0,220,200,.10);
}
.hero h1 { font-size: clamp(34px, 5vw, 52px); margin-bottom: 5px; color: white !important; }
.hero p { color: #D8FFFF !important; font-size: 17px; margin: 4px 0; }
.eyebrow {
    color: #75F1E7;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 11px;
    font-weight: 800;
}
.metric-card, .info-card {
    background: linear-gradient(145deg, #102A3B, #123749);
    border: 1px solid #205365;
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 7px 24px rgba(0,0,0,.16);
    min-height: 120px;
}
.metric-card h2 { color: var(--cyan) !important; font-size: 32px; margin: 0; }
.metric-card p { color: #B9D3DD; margin: 7px 0 0 0; }
.info-card { min-height: auto; margin-bottom: 10px; }
.info-card strong { color: #EAFBFC; }
[data-testid="stMetric"] {
    background: #102A3B;
    border: 1px solid #205365;
    border-radius: 16px;
    padding: 17px;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; }
[data-testid="stMetricValue"] { color: var(--cyan) !important; }
.stButton > button {
    width: 100%;
    background: linear-gradient(120deg, #0F8F91, #0F777F);
    color: white;
    border: 1px solid #25CFC4;
    border-radius: 12px;
    padding: 11px 13px;
    font-weight: 650;
    transition: all .22s ease;
}
.stButton > button:hover {
    background: linear-gradient(120deg, #16BEB4, #0F9999);
    color: white;
    border-color: #80FFF2;
    transform: translateY(-2px);
    box-shadow: 0 7px 20px rgba(38,207,194,.18);
}
[data-testid="stFileUploader"] {
    background: #102A3B;
    border: 1px dashed #278E91;
    border-radius: 15px;
    padding: 15px;
}
.stProgress > div > div > div { background-color: #26CFC2; }
hr { border-color: #244553; }
[data-testid="stAlert"] { border-radius: 13px; }
footer { visibility: hidden; }
.sidebar-brand {
    padding: 16px 13px;
    border: 1px solid #1D5260;
    border-radius: 17px;
    background: linear-gradient(140deg, #102E40, #0C2635);
    margin-bottom: 18px;
}
.sidebar-brand .name { font-size: 25px; font-weight: 850; color: white; }
.sidebar-brand .sub { color: #71DCD6; font-size: 10px; letter-spacing: 1.4px; font-weight: 750; }
.active-page {
    border: 1px solid #2A9D9B;
    background: rgba(28,159,154,.13);
    color: #6EF0E5;
    padding: 9px 12px;
    border-radius: 10px;
    margin: 3px 0 9px 0;
    font-weight: 750;
}
.caption-note { color: #88AAB7; font-size: 12px; }
</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. CHARGEMENT DU MODELE ET DES VISUELS
# ==================================================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

@st.cache_resource
def load_dashboard_panels():
    """
    L'image du tableau de bord est divisée en quatre zones.
    Cela permet de réutiliser ses quatre illustrations sur les pages.
    """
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

def show_page_visual(page_name, caption):
    panels = load_dashboard_panels()
    if panels is not None and page_name in panels:
        st.image(panels[page_name], caption=caption, use_container_width=True)
    else:
        st.info(
            "Illustration non trouvée. Vérifie que le fichier "
            "'Tableau de bord futuriste DermaAI (1).png' est bien "
            "à côté de app.py dans le dépôt GitHub."
        )

# ==================================================
# 4. NAVIGATION
# ==================================================
PAGES = [
    "Accueil",
    "Présentation du CNN",
    "Résultats expérimentaux",
    "Tester une image"
]

if "page" not in st.session_state:
    st.session_state.page = "Accueil"

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="name">🔬 DermaAI</div>
      <div class="sub">MEDICAL ARTIFICIAL INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Navigation")
    for page in PAGES:
        prefix = "●  " if st.session_state.page == page else "　"
        if st.button(prefix + page, key="menu_" + page):
            if st.session_state.page != page:
                st.session_state.page = page
                st.rerun()

    st.divider()
    st.markdown("#### INFORMATIONS")
    st.caption("Dataset : HAM10000")
    st.caption("Architecture : CNN")
    st.caption("Classification : Binaire")
    st.markdown("---")
    st.caption("DermaAI Premium • 2026")

# ==================================================
# 5. ACCUEIL
# ==================================================
if st.session_state.page == "Accueil":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">Deep Learning • Medical imaging</div>
      <h1>DermaAI</h1>
      <p>Intelligence artificielle et dermatoscopie</p>
      <p>Une plateforme académique dédiée à l'étude des CNN appliqués aux images dermatoscopiques.</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.05, 1])
    with left:
        st.title("Bienvenue sur DermaAI")
        st.write("""
        DermaAI est une plateforme académique consacrée à l'étude
        de la classification binaire d'images dermatoscopiques à l'aide
        des réseaux de neurones convolutifs.
        """)
        st.markdown("""
        <div class="info-card">
          <strong>Objectif du projet</strong><br>
          Explorer le prétraitement des images, l'apprentissage profond
          et l'évaluation expérimentale d'un modèle CNN.
        </div>
        """, unsafe_allow_html=True)
    with right:
        show_page_visual("Accueil", "Illustration 3D — intelligence artificielle médicale")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-card"><h2>10 015</h2><p>Images du dataset original</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><h2>7</h2><p>Catégories originales</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><h2>CNN</h2><p>Deep Learning</p></div>', unsafe_allow_html=True)

    st.divider()
    st.subheader("À propos du projet")
    st.write("""
    Le projet utilise le dataset HAM10000 pour entraîner un modèle CNN
    capable de produire une classification expérimentale en deux classes.
    """)
    st.info("Projet académique : les prédictions ne constituent pas un diagnostic médical.")

# ==================================================
# 6. PRESENTATION DU CNN
# ==================================================
elif st.session_state.page == "Présentation du CNN":
    st.title("🧠 Architecture du CNN")
    st.write("Le réseau de neurones convolutif extrait automatiquement des caractéristiques visuelles des images.")

    show_page_visual("Présentation du CNN", "Illustration 3D — réseau neuronal et architecture CNN")

    st.subheader("Architecture utilisée")
    architecture = [
        "Image d'entrée : 128 × 128 × 3",
        "Convolution 2D : 32 filtres",
        "Batch Normalization et ReLU",
        "MaxPooling",
        "Convolution 2D : 64 filtres",
        "Batch Normalization et ReLU",
        "MaxPooling",
        "Convolution 2D : 128 filtres",
        "Global Average Pooling",
        "Dropout",
        "Dense 64",
        "Sortie Sigmoid"
    ]
    for i, layer in enumerate(architecture, 1):
        st.markdown(f"**{i}.** {layer}")

    st.divider()
    st.subheader("Prétraitement des données")
    st.markdown("""
    - Redimensionnement en 128 × 128 pixels.
    - Conversion en RGB.
    - Normalisation entre 0 et 1.
    - Augmentation des données pendant l'entraînement.
    """)
    st.subheader("Classification binaire")
    st.markdown("""
    - **Classe 0 :** nv, bkl, df, vasc.
    - **Classe 1 :** mel, bcc, akiec.
    """)

# ==================================================
# 7. RESULTATS EXPERIMENTAUX
# ==================================================
elif st.session_state.page == "Résultats expérimentaux":
    st.title("📊 Résultats expérimentaux")
    st.write("Performances observées sur le jeu de test du deuxième CNN.")

    show_page_visual("Résultats expérimentaux", "Illustration 3D — visualisation des résultats")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Accuracy", "79,95 %")
    with col2:
        st.metric("F1-score macro", "0,69")
    with col3:
        st.metric("Recall classe 1", "52 %")

    st.divider()
    st.subheader("Indicateurs de performance")
    st.write("Accuracy — 79,95 %")
    st.progress(0.7995)
    st.write("F1-score macro — 0,69")
    st.progress(0.69)
    st.write("Recall classe 1 — 52 %")
    st.progress(0.52)

    st.divider()
    st.subheader("Matrice de confusion")
    st.markdown("""
    | | Prédit classe 0 | Prédit classe 1 |
    |:---|---:|---:|
    | Réel classe 0 | 592 | 89 |
    | Réel classe 1 | 82 | 90 |
    """)
    st.warning("Les performances sont expérimentales et ne permettent pas de conclure à une capacité de diagnostic médical.")

# ==================================================
# 8. TESTER UNE IMAGE
# ==================================================
elif st.session_state.page == "Tester une image":
    st.title("🖼️ Analyse expérimentale d'une image")
    st.write("Téléverse une image pour obtenir la prédiction expérimentale du modèle CNN.")

    show_page_visual("Tester une image", "Illustration 3D — imagerie dermatoscopique et IA")

    uploaded_file = st.file_uploader(
        "Importer une image dermatoscopique",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Image importée", width=400)

        if st.button("🔍 Lancer l'analyse"):
            try:
                with st.spinner("Chargement et analyse du modèle..."):
                    model = load_model()

                    if model is None:
                        st.error("Modèle introuvable. Vérifie le nom du fichier cnn_dermatoscopie (1).keras.")
                    else:
                        resized_image = image.resize(IMAGE_SIZE)
                        array = np.array(resized_image, dtype=np.float32) / 255.0
                        array = np.expand_dims(array, axis=0)
                        prediction = float(model.predict(array, verbose=0)[0][0])

                        st.divider()
                        st.subheader("Résultat de la prédiction")
                        st.metric("Score de sortie du modèle", f"{prediction * 100:.2f} %")

                        if prediction >= THRESHOLD:
                            st.warning("Le modèle classe cette image dans la classe 1.")
                        else:
                            st.success("Le modèle classe cette image dans la classe 0.")

                        st.caption(f"Seuil expérimental : {THRESHOLD:.2f}")
            except Exception as error:
                st.error("Une erreur est survenue pendant l'analyse.")
                st.code(str(error))

    st.info("Attention : ce modèle est un prototype académique. Sa prédiction ne constitue pas un diagnostic médical.")

# ==================================================
# 9. FOOTER
# ==================================================
st.divider()
st.markdown("""
<div style="text-align:center; color:#7FA7B5; padding:15px;">
  🔬 DermaAI Premium — Medical Artificial Intelligence<br>
  Projet académique de Deep Learning
</div>
""", unsafe_allow_html=True)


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

MODEL_PATH = Path(__file__).parent / "cnn_dermatoscopie (1).keras"
IMAGE_SIZE = (128, 128)
THRESHOLD = 0.40

# ==================================================
# 2. DESIGN DARK TURQUOISE
# ==================================================

st.markdown("""
<style>

/* Fond général */
.stApp {
    background: #081522;
    color: #EAF7FA;
}

/* Barre latérale */
[data-testid="stSidebar"] {
    background: #0D2030;
    border-right: 1px solid #173D4A;
}

/* Titres */
h1, h2, h3 {
    color: #F1FAFC !important;
    font-weight: 700;
}

p, label, li {
    color: #B9CED7;
}

/* Bannière */
.hero {
    background: linear-gradient(120deg, #103A49, #087F83);
    border: 1px solid #1B8D91;
    border-radius: 22px;
    padding: 45px 25px;
    text-align: center;
    margin-bottom: 30px;
    box-shadow: 0 10px 35px rgba(0, 220, 200, 0.10);
}

.hero h1 {
    font-size: 50px;
    color: #FFFFFF !important;
}

.hero p {
    color: #D8FFFF !important;
    font-size: 18px;
}

/* Cartes */
.metric-card {
    background: linear-gradient(145deg, #102A3B, #123749);
    border: 1px solid #205365;
    border-radius: 18px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 5px 20px rgba(0,0,0,0.15);
}

.metric-card h2 {
    color: #35D8CC !important;
    font-size: 34px;
}

.metric-card p {
    color: #B9D3DD !important;
}

/* Métriques Streamlit */
[data-testid="stMetric"] {
    background: #102A3B;
    border: 1px solid #205365;
    border-radius: 16px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #B9CED7 !important;
}

[data-testid="stMetricValue"] {
    color: #35D8CC !important;
}

/* Boutons */
.stButton > button {
    width: 100%;
    background: #0F9F9A;
    color: white;
    border: 1px solid #25CFC4;
    border-radius: 12px;
    padding: 11px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #16BEB4;
    color: #FFFFFF;
    border-color: #6AEDE3;
}

/* Champs de formulaire */
[data-testid="stFileUploader"] {
    background: #102A3B;
    border: 1px dashed #278E91;
    border-radius: 15px;
    padding: 15px;
}

/* Barre de progression */
.stProgress > div > div > div {
    background-color: #26CFC2;
}

/* Séparateurs */
hr {
    border-color: #244553;
}

/* Alertes */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Tableaux */
[data-testid="stTable"], [data-testid="stDataFrame"] {
    background: #102A3B;
}

/* Pied de page */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. CHARGEMENT DU MODELE
# ==================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

# ==================================================
# 4. NAVIGATION
# ==================================================

if "page" not in st.session_state:
    st.session_state.page = "Accueil"

with st.sidebar:

    st.markdown("# 🔬 DermaAI")
    st.markdown("**MEDICAL ARTIFICIAL INTELLIGENCE**")

    st.divider()
    st.markdown("### Navigation")

    pages = [
        "Accueil",
        "Présentation du CNN",
        "Résultats expérimentaux",
        "Tester une image"
    ]

    for page in pages:
        if st.button(page, key="menu_" + page):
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
        <h1>🔬 DermaAI</h1>
        <p>Intelligence artificielle et dermatoscopie</p>
        <p>Deep Learning • Convolutional Neural Networks</p>
    </div>
    """, unsafe_allow_html=True)

    st.title("Bienvenue sur DermaAI")

    st.write("""
    DermaAI est une plateforme académique consacrée à
    l'étude de la classification binaire d'images dermatoscopiques
    à l'aide des réseaux de neurones convolutifs.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>10 015</h2>
            <p>Images du dataset original</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2>7</h2>
            <p>Catégories originales</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h2>CNN</h2>
            <p>Deep Learning</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("À propos du projet")

    st.write("""
    Le projet utilise le dataset HAM10000 pour entraîner
    un modèle CNN capable de produire une classification
    expérimentale en deux classes.
    """)

    st.info(
        "Projet académique : les prédictions ne constituent "
        "pas un diagnostic médical."
    )

# ==================================================
# 6. PRESENTATION DU CNN
# ==================================================

elif st.session_state.page == "Présentation du CNN":

    st.title("🧠 Architecture du CNN")

    st.write("""
    Le réseau de neurones convolutif est utilisé pour extraire
    automatiquement des caractéristiques visuelles des images.
    """)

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

    st.write("""
    Performances observées sur le jeu de test du deuxième CNN.
    """)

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

    st.warning("""
    Les performances sont expérimentales et ne permettent
    pas de conclure à une capacité de diagnostic médical.
    """)

# ==================================================
# 8. TESTER UNE IMAGE
# ==================================================

elif st.session_state.page == "Tester une image":

    st.title("🖼️ Analyse expérimentale d'une image")

    st.write("""
    Téléverse une image pour obtenir la prédiction expérimentale
    du modèle CNN.
    """)

    uploaded_file = st.file_uploader(
        "Importer une image dermatoscopique",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Image importée",
            width=400
        )

        if st.button("Lancer l'analyse"):

            try:
                with st.spinner("Chargement et analyse du modèle..."):

                    model = load_model()

                    if model is None:
                        st.error(
                            "Modèle introuvable. Vérifie le nom du fichier."
                        )

                    else:

                        resized_image = image.resize(IMAGE_SIZE)

                        array = np.array(
                            resized_image,
                            dtype=np.float32
                        ) / 255.0

                        array = np.expand_dims(array, axis=0)

                        prediction = float(
                            model.predict(array, verbose=0)[0][0]
                        )

                        st.divider()
                        st.subheader("Résultat de la prédiction")

                        st.metric(
                            "Score de sortie du modèle",
                            f"{prediction * 100:.2f} %"
                        )

                        if prediction >= THRESHOLD:

                            st.warning(
                                "Le modèle classe cette image "
                                "dans la classe 1."
                            )

                        else:

                            st.success(
                                "Le modèle classe cette image "
                                "dans la classe 0."
                            )

                        st.caption(
                            f"Seuil expérimental : {THRESHOLD}"
                        )

            except Exception as error:

                st.error("Une erreur est survenue pendant l'analyse.")
                st.code(str(error))

    st.info("""
    Attention : ce modèle est un prototype académique.
    Sa prédiction ne constitue pas un diagnostic médical.
    """)

# ==================================================
# 9. FOOTER
# ==================================================

st.divider()

st.markdown("""
<div style="text-align:center; color:#7FA7B5; padding:15px;">
    🔬 DermaAI Premium — Medical Artificial Intelligence
    <br>
    Projet académique de Deep Learning
</div>
""", unsafe_allow_html=True)

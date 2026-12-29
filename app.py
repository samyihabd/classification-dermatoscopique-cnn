
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DermaAI Premium",
    page_icon="🔬",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "cnn_dermatoscopie (1).keras"
IMAGE_SIZE = (128, 128)
THRESHOLD = 0.40

# --------------------------------------------------
# STYLE
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071526, #102b43);
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #0b1d30;
}

h1, h2, h3, p, label {
    color: #f2f8ff;
}

.hero {
    padding: 35px;
    border-radius: 18px;
    background: linear-gradient(120deg, #123b59, #087e8b);
    text-align: center;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 48px;
    margin-bottom: 8px;
}

.hero p {
    font-size: 19px;
}

.metric {
    background: #12324b;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #1e6077;
}

.metric h2 {
    color: #45d6d0;
    font-size: 30px;
}

.metric p {
    font-size: 15px;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    border: 1px solid #32c9c3;
    background-color: #123b59;
    color: white;
    padding: 10px;
}

.stButton > button:hover {
    background-color: #087e8b;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

if "page" not in st.session_state:
    st.session_state.page = "Accueil"

with st.sidebar:
    st.markdown("# 🔬 DermaAI")
    st.markdown("### PREMIUM MEDICAL AI")
    st.divider()

    st.markdown("### Navigation")

    pages = [
        "Accueil",
        "Présentation du CNN",
        "Résultats expérimentaux",
        "Tester une image"
    ]

    for page in pages:
        if st.button(page, key="nav_" + page):
            st.session_state.page = page
            st.rerun()

    st.divider()
    st.caption("Dataset : HAM10000")
    st.caption("Deep Learning : CNN")
    st.caption("Classification : Binaire")

# --------------------------------------------------
# PAGE ACCUEIL
# --------------------------------------------------

if st.session_state.page == "Accueil":

    st.markdown("""
    <div class="hero">
        <h1>🔬 DermaAI</h1>
        <p>Intelligence artificielle et analyse d'images dermatoscopiques</p>
        <p>Classification binaire basée sur les réseaux de neurones convolutifs</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Bienvenue sur DermaAI")

    st.write("""
    DermaAI est un projet académique utilisant le Deep Learning
    et les réseaux de neurones convolutifs (CNN) pour étudier
    la classification binaire d'images dermatoscopiques.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric">
            <h2>10 015</h2>
            <p>Images dans le dataset original</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric">
            <h2>7</h2>
            <p>Catégories originales</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric">
            <h2>CNN</h2>
            <p>Modèle de Deep Learning</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Ce projet est destiné à l'apprentissage et à la recherche. "
        "Il ne remplace pas l'avis d'un professionnel de santé."
    )

# --------------------------------------------------
# PAGE PRESENTATION CNN
# --------------------------------------------------

elif st.session_state.page == "Présentation du CNN":

    st.title("🧠 Présentation du CNN")

    st.write("""
    Un réseau de neurones convolutif (CNN) est une architecture
    de Deep Learning adaptée à l'analyse des images.
    """)

    st.subheader("Architecture utilisée")

    st.markdown("""
    1. **Couche d'entrée :** image RGB de taille 128 × 128.
    2. **Convolution 2D :** extraction des caractéristiques.
    3. **Batch Normalization :** stabilisation de l'apprentissage.
    4. **ReLU :** fonction d'activation.
    5. **MaxPooling :** réduction des dimensions.
    6. **Global Average Pooling :** réduction des caractéristiques.
    7. **Dropout :** régularisation.
    8. **Dense :** classification finale.
    9. **Sigmoid :** prédiction binaire.
    """)

    st.subheader("Prétraitement des images")

    st.write("""
    - Redimensionnement en 128 × 128 pixels.
    - Conversion en images RGB.
    - Normalisation des pixels entre 0 et 1.
    - Augmentation des données pendant l'entraînement.
    """)

    st.subheader("Classes étudiées")

    st.write("""
    - Classe 0 : nv, bkl, df, vasc.
    - Classe 1 : mel, bcc, akiec.
    """)

# --------------------------------------------------
# PAGE RESULTATS
# --------------------------------------------------

elif st.session_state.page == "Résultats expérimentaux":

    st.title("📊 Résultats expérimentaux")

    st.write("""
    Les résultats ci-dessous correspondent aux performances
    expérimentales observées sur le jeu de test du deuxième CNN.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", "79,95 %")

    with col2:
        st.metric("F1-score macro", "0,69")

    with col3:
        st.metric("Recall classe 1", "52 %")

    st.divider()

    st.subheader("Visualisation des performances")

    st.write("**Accuracy — 79,95 %**")
    st.progress(0.7995)

    st.write("**F1-score macro — 0,69**")
    st.progress(0.69)

    st.write("**Recall classe 1 — 52 %**")
    st.progress(0.52)

    st.divider()

    st.subheader("Matrice de confusion")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        | | Prédit classe 0 | Prédit classe 1 |
        |---|---:|---:|
        | Réel classe 0 | 592 | 89 |
        | Réel classe 1 | 82 | 90 |
        """)

    with col2:
        st.write("""
        **Interprétation :**

        - 592 exemples de classe 0 correctement classés.
        - 90 exemples de classe 1 correctement classés.
        - 89 exemples de classe 0 classés en classe 1.
        - 82 exemples de classe 1 classés en classe 0.
        """)

    st.warning("""
    Ces résultats sont expérimentaux. Les performances ne démontrent
    pas une capacité de diagnostic médical.
    """)

# --------------------------------------------------
# CHARGEMENT DU MODELE
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

# --------------------------------------------------
# PAGE TESTER UNE IMAGE
# --------------------------------------------------

elif st.session_state.page == "Tester une image":

    st.title("🖼️ Tester une image")

    st.write("""
    Téléverse une image dermatoscopique pour obtenir
    une prédiction expérimentale du modèle.
    """)

    uploaded_file = st.file_uploader(
        "Choisir une image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Image téléversée",
            width=350
        )

        if st.button("Analyser l'image"):

            with st.spinner("Analyse en cours..."):

                try:
                    model = load_model()

                    if model is None:
                        st.error(
                            "Modèle introuvable. Vérifie le nom du fichier "
                            "dans ton dépôt GitHub."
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

                        st.subheader("Résultat expérimental")

                        st.metric(
                            "Score prédit",
                            f"{prediction * 100:.2f} %"
                        )

                        if prediction >= THRESHOLD:
                            st.warning(
                                "Le modèle classe cette image dans "
                                "la classe 1."
                            )
                        else:
                            st.success(
                                "Le modèle classe cette image dans "
                                "la classe 0."
                            )

                        st.caption(
                            f"Seuil expérimental utilisé : {THRESHOLD}"
                        )

                except Exception as error:
                    st.error("Une erreur est survenue pendant l'analyse.")
                    st.code(str(error))

    st.info("""
    **Important :** cette prédiction est uniquement expérimentale.
    Elle ne constitue pas un diagnostic médical et ne permet pas
    de déterminer si une personne est malade.
    """)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>🔬 DermaAI Premium — Projet académique Deep Learning</center>",
    unsafe_allow_html=True
)

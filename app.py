
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DermaAI Premium",
    page_icon="🔬",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "cnn_dermatoscopie (1).keras"
IMAGE_SIZE = (128, 128)
THRESHOLD = 0.40

# ==================================================
# 2. STYLE
# ==================================================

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
    color: white;
}

.hero p {
    font-size: 19px;
    color: white;
}

.metric-card {
    background: #12324b;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #1e6077;
}

.metric-card h2 {
    color: #45d6d0;
    font-size: 30px;
}

.metric-card p {
    color: white;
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
# 4. MENU DE NAVIGATION
# ==================================================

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
        if st.button(page, key="menu_" + page):
            st.session_state.page = page
            st.rerun()

    st.divider()
    st.caption("Dataset : HAM10000")
    st.caption("Deep Learning : CNN")
    st.caption("Classification : Binaire")

# ==================================================
# 5. PAGE ACCUEIL
# ==================================================

if st.session_state.page == "Accueil":

    st.markdown("""
    <div class="hero">
        <h1>🔬 DermaAI</h1>
        <p>Intelligence artificielle et dermatoscopie</p>
        <p>Classification binaire avec les réseaux de neurones convolutifs</p>
    </div>
    """, unsafe_allow_html=True)

    st.title("Bienvenue sur DermaAI")

    st.write("""
    DermaAI est un projet académique qui utilise le Deep Learning
    et les réseaux de neurones convolutifs (CNN) pour étudier
    la classification binaire des images dermatoscopiques.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>10 015</h2>
            <p>Images dans le dataset original</p>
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
            <p>Modèle de Deep Learning</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("""
    Projet académique destiné à l'apprentissage et à la recherche.
    Il ne remplace pas une évaluation médicale professionnelle.
    """)

# ==================================================
# 6. PAGE PRESENTATION CNN
# ==================================================

elif st.session_state.page == "Présentation du CNN":

    st.title("🧠 Présentation du CNN")

    st.write("""
    Un réseau de neurones convolutif (CNN) est une architecture
    de Deep Learning particulièrement adaptée à l'analyse des images.
    """)

    st.subheader("Architecture du modèle")

    st.markdown("""
    1. Couche d'entrée : image RGB de 128 × 128 pixels.
    2. Convolution 2D : extraction des caractéristiques.
    3. Batch Normalization : stabilisation de l'apprentissage.
    4. ReLU : fonction d'activation.
    5. MaxPooling : réduction des dimensions.
    6. Global Average Pooling : réduction des caractéristiques.
    7. Dropout : régularisation.
    8. Dense : classification.
    9. Sigmoid : sortie binaire.
    """)

    st.subheader("Prétraitement")

    st.markdown("""
    - Redimensionnement en 128 × 128 pixels.
    - Conversion en RGB.
    - Normalisation des pixels entre 0 et 1.
    - Augmentation des données pendant l'entraînement.
    """)

    st.subheader("Classes étudiées")

    st.markdown("""
    - Classe 0 : nv, bkl, df, vasc.
    - Classe 1 : mel, bcc, akiec.
    """)

# ==================================================
# 7. PAGE RESULTATS EXPERIMENTAUX
# ==================================================

elif st.session_state.page == "Résultats expérimentaux":

    st.title("📊 Résultats expérimentaux")

    st.write("""
    Les résultats présentés correspondent aux performances
    expérimentales obtenues avec le deuxième CNN sur le jeu de test.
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
    Ces résultats sont expérimentaux. Ils ne démontrent pas
    une capacité de diagnostic médical.
    """)

# ==================================================
# 8. PAGE TESTER UNE IMAGE
# ==================================================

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

            try:
                with st.spinner("Analyse en cours..."):

                    model = load_model()

                    if model is None:
                        st.error(
                            "Modèle introuvable. Vérifie le nom "
                            "du fichier dans GitHub."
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
                st.error("Une erreur est survenue.")
                st.code(str(error))

    st.info("""
    Cette prédiction est uniquement expérimentale.
    Elle ne constitue pas un diagnostic médical et ne permet
    pas de déterminer l'état de santé d'une personne.
    """)

# ==================================================
# 9. PIED DE PAGE
# ==================================================

st.divider()

st.markdown(
    "<center>🔬 DermaAI Premium — Projet académique Deep Learning</center>",
    unsafe_allow_html=True
)

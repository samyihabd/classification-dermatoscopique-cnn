
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# -----------------------------
# CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="DermaAI | Analyse dermatoscopique",
    page_icon="🔬",
    layout="wide"
)

# -----------------------------
# STYLE CSS
# -----------------------------
st.markdown("""
<style>
.stApp {
    background: #f4f8fc;
    color: #18324b;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #e5f3ff, #ffffff);
    border: 1px solid #d7e9f7;
    border-radius: 22px;
    padding: 35px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #125b91;
    font-size: 42px;
    margin-bottom: 10px;
}

.hero p {
    color: #45677f;
    font-size: 17px;
}

.section-title {
    color: #125b91;
    font-size: 25px;
    font-weight: 700;
    margin-top: 20px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #dceaf5;
    min-height: 130px;
    box-shadow: 0 3px 12px rgba(30, 90, 130, 0.05);
}

.info-card h3 {
    color: #17699f;
    margin-top: 0;
}

.info-card p {
    color: #536d80;
}

.result-card {
    background: #eaf5ff;
    border: 1px solid #b9dcf4;
    border-radius: 16px;
    padding: 22px;
    margin-top: 15px;
}

.stButton button {
    background: #1676b8;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 24px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# EN-TÊTE
# -----------------------------
st.markdown("""
<div class="hero">
    <h1>🔬 DermaAI</h1>
    <p>
        Classification binaire d'images dermatoscopiques
        à l'aide du Deep Learning et des réseaux CNN.
    </p>
    <p>
        Une plateforme académique de démonstration
        de l'intelligence artificielle appliquée aux images.
    </p>
</div>
""", unsafe_allow_html=True)

# Illustration décorative
st.image(
    "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?w=1200",
    caption="Illustration d'un environnement scientifique et médical",
    use_container_width=True
)

# -----------------------------
# PRESENTATION
# -----------------------------
st.markdown('<div class="section-title">Présentation du projet</div>',
            unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>🧠 Deep Learning</h3>
        <p>Utilisation des réseaux de neurones convolutifs (CNN).</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>🖼️ Images</h3>
        <p>Étude d'images dermatoscopiques de la base HAM10000.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>📊 Classification</h3>
        <p>Classification expérimentale en deux classes.</p>
    </div>
    """, unsafe_allow_html=True)

# -----------------------------
# INFORMATIONS DATASET
# -----------------------------
st.markdown('<div class="section-title">Base de données</div>',
            unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

c1.metric("Images disponibles", "8 777")
c2.metric("Classes", "2")
c3.metric("Taille des images", "128 × 128")

st.markdown("""
**Correspondance des classes :**

- Classe 0 : nv, bkl, df, vasc
- Classe 1 : mel, bcc, akiec
""")

# -----------------------------
# ARCHITECTURE CNN
# -----------------------------
st.markdown('<div class="section-title">Architecture du modèle CNN</div>',
            unsafe_allow_html=True)

st.markdown("""
Le modèle utilise plusieurs couches convolutives pour extraire
les caractéristiques visuelles des images.

- Couches Conv2D et BatchNormalization
- Couches MaxPooling
- GlobalAveragePooling2D
- Dropout pour limiter le surapprentissage
- Couche Dense avec activation sigmoid
""")

# -----------------------------
# PERFORMANCES
# -----------------------------
st.markdown('<div class="section-title">Résultats expérimentaux</div>',
            unsafe_allow_html=True)

r1, r2, r3 = st.columns(3)

r1.metric("Accuracy du test", "79,95 %")
r2.metric("F1-score macro", "0,69")
r3.metric("Recall classe 1", "52 %")

st.info(
    "Ces résultats proviennent de l'évaluation expérimentale "
    "sur le jeu de test. Ils ne représentent pas une validation clinique."
)

# -----------------------------
# CHARGEMENT DU MODELE
# -----------------------------
MODEL_PATH = Path(__file__).parent / "cnn_dermatoscopie (1).keras"

@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model(MODEL_PATH)

st.markdown('<div class="section-title">Tester une image</div>',
            unsafe_allow_html=True)

st.write(
    "Importe une image dermatoscopique pour observer "
    "la sortie expérimentale du modèle."
)

uploaded_file = st.file_uploader(
    "Choisir une image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col_img, col_result = st.columns([1, 1])

    with col_img:
        st.image(
            image,
            caption="Image importée",
            use_container_width=True
        )

    if st.button("Lancer la classification"):

        try:
            model = load_cnn_model()

            resized_image = image.resize((128, 128))
            image_array = np.array(resized_image, dtype=np.float32)
            image_array = image_array / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            prediction = float(model.predict(image_array, verbose=0)[0][0])

            with col_result:
                st.markdown('<div class="result-card">',
                            unsafe_allow_html=True)

                st.subheader("Résultat expérimental")

                st.write(f"Score du modèle : {prediction:.4f}")

                if prediction >= 0.4:
                    st.warning("Classe prédite : Classe 1")
                else:
                    st.success("Classe prédite : Classe 0")

                st.caption(
                    "Seuil expérimental utilisé : 0,4. "
                    "Cette sortie n'est pas un diagnostic médical."
                )

                st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.error("Impossible de charger le modèle ou de traiter l'image.")
            st.caption(str(e))

# -----------------------------
# AVERTISSEMENT
# -----------------------------
st.divider()

st.warning("""
**Avertissement important**

DermaAI est un projet académique de démonstration.
Il ne constitue pas un dispositif médical et ne permet pas
de diagnostiquer une maladie. Toute question de santé doit
être évaluée par un professionnel de santé.
""")

st.caption("DermaAI — Projet académique de Deep Learning")
```


import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Classification binaire dermatoscopique",
    page_icon="🔬",
    layout="wide"
)

# TITRE
st.title("🔬 Classification binaire d'images dermatoscopiques")

st.markdown("""
### Projet académique — Deep Learning et CNN

Cette application présente un prototype expérimental de
classification binaire d'images dermatoscopiques avec le dataset HAM10000.
""")

st.info(
    "Cette application est destinée à l'expérimentation académique. "
    "Elle ne constitue pas un outil de diagnostic médical."
)

# 1. INFORMATIONS SUR LE DATASET
st.header("1. Présentation du dataset HAM10000")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Images initiales", "10 015")
col2.metric("Images utilisées", "8 777")
col3.metric("Catégories", "7")
col4.metric("Classes", "2")

st.markdown("""
Les sept catégories utilisées :

- NV : Nævus mélanocytaires
- MEL : Mélanomes
- BKL : Lésions kératosiques bénignes
- BCC : Carcinomes basocellulaires
- AKIEC : Kératoses actiniques et carcinomes intraépidermiques
- VASC : Lésions vasculaires
- DF : Dermatofibromes
""")

st.markdown("""
**Regroupement binaire :**

- Classe 0 : NV, BKL, DF et VASC.
- Classe 1 : MEL, BCC et AKIEC.
""")

# 2. ARCHITECTURE CNN
st.header("2. Architecture du modèle CNN")

st.markdown("""
Le modèle utilise un réseau de neurones convolutif (CNN).

Principales étapes :

1. Image RGB redimensionnée en 128 × 128 pixels.
2. Couches convolutives pour extraire les caractéristiques.
3. Batch Normalization et fonctions ReLU.
4. MaxPooling pour réduire les dimensions.
5. Global Average Pooling.
6. Dropout pour limiter le surapprentissage.
7. Couche Dense avec activation sigmoïde pour la classification binaire.
""")

# 3. PERFORMANCES
st.header("3. Performances expérimentales")

st.markdown("""
Les résultats ci-dessous correspondent aux évaluations
expérimentales précédemment obtenues sur le jeu de test.
""")

col1, col2 = st.columns(2)

with col1:
    st.subheader("CNN 1")
    st.metric("Exactitude (Accuracy)", "≈ 60 %")
    st.metric("F1-score macro", "≈ 0,58")

with col2:
    st.subheader("CNN 2")
    st.metric("Exactitude (Accuracy)", "79,95 %")
    st.metric("F1-score macro", "≈ 0,69")

st.warning(
    "Ces résultats sont expérimentaux. La classe 1 reste moins "
    "bien reconnue que la classe 0. Les performances ne permettent "
    "pas une utilisation clinique."
)

# 4. CLASSIFICATION
st.header("4. Tester le modèle CNN")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "/content/cnn_dermatoscopie.keras"
    )

model = load_model()

uploaded_file = st.file_uploader(
    "Choisir une image dermatoscopique",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Image sélectionnée",
            use_container_width=True
        )

    image_resized = image.resize((128, 128))
    image_array = np.array(image_resized) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    prediction = float(
        model.predict(image_array, verbose=0)[0][0]
    )

    seuil = 0.4

    with col2:
        st.subheader("Résultat de la classification")

        st.metric(
            "Score de sortie du modèle",
            f"{prediction:.4f}"
        )

        if prediction >= seuil:
            st.warning("Classe prédite : 1")

            st.markdown("""
            **Catégories associées :**

            - MEL : Mélanomes
            - BCC : Carcinomes basocellulaires
            - AKIEC : Kératoses actiniques et carcinomes intraépidermiques
            """)

        else:
            st.success("Classe prédite : 0")

            st.markdown("""
            **Catégories associées :**

            - NV : Nævus mélanocytaires
            - BKL : Lésions kératosiques bénignes
            - DF : Dermatofibromes
            - VASC : Lésions vasculaires
            """)

    st.caption(
        "Le score affiché est une sortie du modèle et ne constitue "
        "pas une probabilité médicale calibrée."
    )

# PIED DE PAGE
st.divider()

st.caption(
    "Projet académique de classification binaire par Deep Learning. "
    "Les prédictions sont expérimentales et ne constituent pas "
    "un diagnostic médical."
)


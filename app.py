
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DermaAI | Premium Medical AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "cnn_dermatoscopie (1).keras"
THRESHOLD = 0.4

# ==================================================
# DESIGN PREMIUM
# ==================================================

st.markdown("""
<style>

/* GENERAL */
.stApp {
    background: #f3f7fb;
    color: #17324d;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #092b46, #104d70);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* TITLES */
h1, h2, h3 {
    color: #123c5a;
}

.section-title {
    color: #123c5a;
    font-size: 27px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* HERO */
.hero {
    background: linear-gradient(120deg, #092b46, #126b91);
    padding: 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(9,43,70,0.15);
}

.hero h1 {
    color: white !important;
    font-size: 43px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #d9f2ff;
    font-size: 17px;
}

.hero-tag {
    background: rgba(255,255,255,0.15);
    padding: 7px 13px;
    border-radius: 20px;
    display: inline-block;
    font-size: 13px;
    margin-bottom: 12px;
}

/* CARDS */
.card {
    background: white;
    border: 1px solid #dfebf3;
    border-radius: 17px;
    padding: 22px;
    min-height: 150px;
    box-shadow: 0 5px 18px rgba(20,70,100,0.05);
}

.card h3 {
    color: #147da4;
    font-size: 19px;
    margin-bottom: 10px;
}

.card p {
    color: #60798b;
    font-size: 14px;
}

/* METRICS */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #dfebf3;
    padding: 18px;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(20,70,100,0.04);
}

[data-testid="stMetricLabel"] {
    color: #52748a;
}

[data-testid="stMetricValue"] {
    color: #087da5;
}

/* BUTTONS */
.stButton button {
    background: linear-gradient(90deg, #087da5, #16a6ae);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 12px 22px;
    font-weight: 650;
    width: 100%;
}

.stButton button:hover {
    background: #075b7c;
    color: white;
}

/* UPLOADER */
[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #8bc6dc;
    border-radius: 17px;
    padding: 18px;
}

/* RESULT */
.result-box {
    background: linear-gradient(120deg, #e5f7fb, #ffffff);
    border: 1px solid #b9e1ed;
    border-radius: 17px;
    padding: 24px;
    margin-top: 15px;
}

.footer {
    text-align: center;
    color: #7891a2;
    font-size: 13px;
    padding: 25px;
}

hr {
    border-color: #dce9f1;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:
    st.markdown("# 🔬 DermaAI")
    st.markdown("### PREMIUM MEDICAL AI")
    st.divider()

    st.markdown("**Navigation**")
    st.markdown("🏠 Accueil")
    st.markdown("🧠 Présentation du CNN")
    st.markdown("📊 Résultats expérimentaux")
    st.markdown("🖼️ Tester une image")

    st.divider()

    st.markdown("**Informations du projet**")
    st.caption("Dataset : HAM10000")
    st.caption("Deep Learning : CNN")
    st.caption("Classification : Binaire")
    st.caption("Image : 128 × 128 pixels")

# ==================================================
# HEADER
# ==================================================

left, right = st.columns([1.5, 1])

with left:
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">ARTIFICIAL INTELLIGENCE · MEDICAL RESEARCH</div>
        <h1>DermaAI</h1>
        <p>
        Classification binaire d'images dermatoscopiques
        à l'aide du Deep Learning et des réseaux CNN.
        </p>
        <p>
        Une plateforme académique dédiée à l'exploration
        de l'intelligence artificielle appliquée aux images.
        </p>
    </div>
    """, unsafe_allow_html=True)

with right:
    st.image(
        "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?w=900",
        caption="Technologie et recherche médicale",
        use_container_width=True
    )

# ==================================================
# PRESENTATION
# ==================================================

st.markdown(
    '<div class="section-title">✦ Présentation du projet</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="card">
        <h3>🧠 Deep Learning</h3>
        <p>
        Exploitation des réseaux de neurones convolutifs
        pour apprendre des caractéristiques visuelles.
        </p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="card">
        <h3>🖼️ Dermatoscopie</h3>
        <p>
        Utilisation d'images issues de la base de données
        publique HAM10000.
        </p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="card">
        <h3>📊 Classification</h3>
        <p>
        Étude expérimentale d'une classification
        d'images en deux classes.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==================================================
# DATASET
# ==================================================

st.markdown(
    '<div class="section-title">✦ Base de données HAM10000</div>',
    unsafe_allow_html=True
)

m1, m2, m3 = st.columns(3)

m1.metric("Images disponibles", "8 777")
m2.metric("Classes étudiées", "2")
m3.metric("Résolution", "128 × 128")

st.markdown("""
<div class="card">
    <h3>Correspondance des classes</h3>
    <p><b>Classe 0 :</b> nv, bkl, df, vasc</p>
    <p><b>Classe 1 :</b> mel, bcc, akiec</p>
    <p>
    Les catégories sont regroupées selon la correspondance
    binaire définie pour cette expérimentation.
    </p>
</div>
""", unsafe_allow_html=True)

# ==================================================
# CNN ARCHITECTURE
# ==================================================

st.markdown(
    '<div class="section-title">✦ Architecture du modèle CNN</div>',
    unsafe_allow_html=True
)

a1, a2 = st.columns([1.2, 1])

with a1:
    st.markdown("""
    <div class="card">
        <h3>Architecture utilisée</h3>
        <p>01 — Prétraitement des images RGB</p>
        <p>02 — Couches Conv2D</p>
        <p>03 — BatchNormalization et ReLU</p>
        <p>04 — MaxPooling</p>
        <p>05 — GlobalAveragePooling2D</p>
        <p>06 — Dropout et couche Dense</p>
        <p>07 — Sortie sigmoid pour la classification binaire</p>
    </div>
    """, unsafe_allow_html=True)

with a2:
    st.image(
        "https://images.unsplash.com/photo-1635070041078-e363dbe005cb?w=900",
        caption="Illustration scientifique et intelligence artificielle",
        use_container_width=True
    )

# ==================================================
# EXPERIMENTAL RESULTS
# ==================================================

st.markdown(
    '<div class="section-title">✦ Résultats expérimentaux</div>',
    unsafe_allow_html=True
)

r1, r2, r3 = st.columns(3)

r1.metric("Accuracy test", "79,95 %")
r2.metric("F1-score macro", "0,69")
r3.metric("Recall classe 1", "52 %")

st.markdown("#### Performance du modèle")

st.bar_chart({
    "Score (%)": {
        "Accuracy": 79.95,
        "F1-score macro": 69,
        "Recall classe 1": 52
    }
})

st.info(
    "Les résultats présentés correspondent à l'évaluation "
    "expérimentale sur le jeu de test. Ils ne constituent "
    "pas une validation clinique."
)

# ==================================================
# IMAGE CLASSIFICATION
# ==================================================

st.markdown(
    '<div class="section-title">✦ Tester une image</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="card">
    <h3>Analyse expérimentale d'une image</h3>
    <p>
    Importe une image dermatoscopique au format JPG, JPEG ou PNG.
    Le modèle effectuera une prédiction selon les deux classes
    définies dans ce projet.
    </p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Sélectionner une image dermatoscopique",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Image importée",
            use_container_width=True
        )

    with col2:
        st.markdown("### Image prête")
        st.write("Format : RGB")
        st.write("Résolution du modèle : 128 × 128")
        st.write("Seuil expérimental : 0,4")

        if st.button("🚀 Lancer la classification"):

            try:
                if not MODEL_PATH.exists():
                    st.error(
                        "Le fichier du modèle est introuvable. "
                        "Vérifie son nom dans le dépôt GitHub."
                    )
                else:

                    with st.spinner("Chargement du modèle et prédiction..."):

                        @st.cache_resource
                        def load_model():
                            return tf.keras.models.load_model(
                                str(MODEL_PATH),
                                compile=False
                            )

                        model = load_model()

                        resized = image.resize((128, 128))

                        array = np.array(
                            resized,
                            dtype=np.float32
                        ) / 255.0

                        array = np.expand_dims(array, axis=0)

                        prediction = float(
                            model.predict(array, verbose=0)[0][0]
                        )

                    st.markdown(
                        '<div class="result-box">',
                        unsafe_allow_html=True
                    )

                    st.markdown("### Résultat expérimental")

                    st.metric(
                        "Score de sortie du modèle",
                        f"{prediction:.4f}"
                    )

                    st.progress(
                        max(0.0, min(1.0, prediction))
                    )

                    if prediction >= THRESHOLD:
                        st.warning("Classe prédite : Classe 1")
                    else:
                        st.success("Classe prédite : Classe 0")

                    st.caption(
                        "Seuil utilisé : 0,4. "
                        "Cette prédiction est expérimentale "
                        "et ne constitue pas un diagnostic médical."
                    )

                    st.markdown("</div>", unsafe_allow_html=True)

            except Exception as e:
                st.error(
                    "Une erreur est survenue pendant "
                    "le chargement ou la prédiction."
                )
                st.caption(str(e))

# ==================================================
# DISCLAIMER
# ==================================================

st.divider()

st.markdown("""
<div class="card">
    <h3>⚠️ Avertissement important</h3>
    <p>
    DermaAI est un projet académique de démonstration.
    Il ne constitue pas un dispositif médical et ne permet
    pas de diagnostiquer une maladie.
    </p>
    <p>
    Les résultats du modèle sont expérimentaux et ne doivent
    pas être utilisés pour prendre une décision médicale.
    Toute question de santé doit être évaluée par un
    professionnel de santé.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    🔬 DermaAI — Projet académique de Deep Learning<br>
    HAM10000 · CNN · TensorFlow
</div>
""", unsafe_allow_html=True)

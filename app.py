import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
from PIL import Image
from pathlib import Path
import hashlib

# =========================================================
# DERMAAI PREMIUM — détection automatique de photos
# Le détecteur cherche des zones rectangulaires distinctes.
# Il peut échouer si les photos se chevauchent, sont sans
# séparation visible ou si le montage est très complexe.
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

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root{--bg:#07111f;--surface:#101e31;--line:rgba(133,176,205,.17);--cyan:#54e0d0;--blue:#6da8ff;--text:#f3f7fc;--muted:#a9bbcf}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(ellipse at 85% 0%,rgba(48,112,190,.18),transparent 34%),radial-gradient(ellipse at 0% 35%,rgba(31,180,166,.10),transparent 30%),#07111f;color:var(--text)}
[data-testid="stHeader"]{background:rgba(7,17,31,.78)}
[data-testid="stMainBlockContainer"]{max-width:1440px;padding-top:2rem;padding-bottom:2rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101e31,#0b1728);border-right:1px solid var(--line)}
h1,h2,h3,h4{color:var(--text)!important;font-family:'Manrope',sans-serif!important;letter-spacing:-.03em}
p,li,label,.stMarkdown{color:var(--muted)}
.hero{padding:38px;border:1px solid rgba(84,224,208,.25);border-radius:25px;background:radial-gradient(circle at 88% 20%,rgba(109,168,255,.24),transparent 28%),linear-gradient(115deg,#142b43,#123b4b 55%,#124a50);margin-bottom:25px}
.hero h1{color:white!important;font-size:clamp(2.8rem,6vw,4.5rem)!important;margin:0}
.eyebrow,.section-kicker{color:var(--cyan);font-size:.72rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase}
.panel,.result-card{background:linear-gradient(145deg,rgba(20,38,59,.97),rgba(14,31,49,.97));border:1px solid var(--line);border-radius:19px;padding:22px;margin-bottom:12px}
.panel-accent{border-left:3px solid var(--cyan)}
.stat-card{background:linear-gradient(145deg,#142a42,#102237);border:1px solid rgba(109,168,255,.19);border-radius:17px;padding:20px;min-height:110px}
.stat-value{color:var(--cyan);font:800 1.8rem 'Manrope',sans-serif}
.stat-label{color:#b5c7d9;font-size:.88rem;margin-top:5px}
.tag{display:inline-block;color:#9cf4e9;background:rgba(84,224,208,.09);border:1px solid rgba(84,224,208,.2);border-radius:999px;padding:6px 11px;font-size:.75rem;font-weight:700;margin:4px}
.sidebar-logo{background:linear-gradient(135deg,#18344e,#123b48);border:1px solid rgba(84,224,208,.24);border-radius:17px;padding:17px;margin:4px 0 20px}
.brand{color:white;font:800 1.6rem 'Manrope',sans-serif}
.sub{color:#83e8df;font-size:.62rem;letter-spacing:.13em;font-weight:800}
.nav-label{color:#7894ad;font-size:.67rem;font-weight:800;letter-spacing:.16em;margin:12px 0 8px 5px}
.stButton>button{color:white!important;background:linear-gradient(110deg,#087f83,#176aa0)!important;border:1px solid #54e0d0!important;border-radius:12px!important;font-weight:800!important;min-height:46px}
.stButton>button:hover{background:linear-gradient(110deg,#12a99f,#2588c5)!important}
[data-testid="stFileUploader"]{background:rgba(18,36,56,.8);border:1px dashed rgba(84,224,208,.48);border-radius:17px;padding:12px}
[data-testid="stFileUploader"],[data-testid="stFileUploader"] label,[data-testid="stFileUploader"] section,[data-testid="stFileUploader"] small,[data-testid="stFileUploaderDropzoneInstructions"] span{color:#f3f7fc!important}
[data-testid="stFileUploader"] button{color:white!important;background:#176a78!important;border:1px solid #54e0d0!important}
[data-testid="stMetric"]{background:linear-gradient(145deg,#142a42,#102237);border:1px solid var(--line);border-radius:15px;padding:15px}
[data-testid="stMetricLabel"]{color:#afc1d3!important}
[data-testid="stMetricValue"]{color:var(--cyan)!important}
.caption-note,[data-testid="stCaptionContainer"]{color:#819bb2!important}
hr{border-color:var(--line)} footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)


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


def detect_photos(pil_image):
    """
    Détection automatique approximative de panneaux rectangulaires.
    Renvoie des crops triés de haut en bas puis de gauche à droite.
    """
    rgb = np.array(pil_image.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = min(1.0, 1800 / max(h, w))
    if scale < 1:
        work = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        work = rgb.copy()

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 110)

    # Fermer de petites interruptions dans les contours, sans imposer de grille.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape
    image_area = H * W
    candidates = []

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cw * ch
        if area < image_area * 0.012:
            continue
        if cw < W * 0.07 or ch < H * 0.07:
            continue
        if cw > W * 0.98 and ch > H * 0.98:
            continue
        # Filtre les formes extrêmement fines, typiques de textes/bordures.
        ratio = cw / max(ch, 1)
        if ratio < 0.18 or ratio > 5.5:
            continue
        candidates.append((x, y, x + cw, y + ch, area))

    # Supprimer les rectangles presque identiques / imbriqués.
    candidates.sort(key=lambda b: b[4], reverse=True)
    kept = []
    for box in candidates:
        x1, y1, x2, y2, area = box
        duplicate = False
        for k in kept:
            ix1, iy1, ix2, iy2, _ = k
            ix1i, iy1i = max(x1, ix1), max(y1, iy1)
            ix2i, iy2i = min(x2, ix2), min(y2, iy2)
            inter = max(0, ix2i - ix1i) * max(0, iy2i - iy1i)
            smaller = min(area, k[4])
            if smaller and inter / smaller > 0.82:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)

    # Ne garder que des régions suffisamment grandes, puis trier visuellement.
    kept.sort(key=lambda b: (b[1], b[0]))
    if not kept:
        return [], "Aucun contour rectangulaire fiable n'a été détecté."

    # Convertir les coordonnées depuis l'image réduite vers l'image originale.
    crops = []
    for x1, y1, x2, y2, _ in kept:
        left = max(0, int(x1 / scale))
        top = max(0, int(y1 / scale))
        right = min(w, int(x2 / scale))
        bottom = min(h, int(y2 / scale))
        if right - left >= 40 and bottom - top >= 40:
            crops.append(pil_image.convert("RGB").crop((left, top, right, bottom)))

    # Un grand rectangle unique correspond souvent à l'image entière : éviter
    # de le présenter comme plusieurs détections.
    if len(crops) == 1 and crops[0].size[0] * crops[0].size[1] > pil_image.size[0] * pil_image.size[1] * 0.78:
        return [], "L'image semble former un seul panneau ou les séparations ne sont pas assez visibles."
    return crops, None


def predict_one(model, image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return float(model.predict(np.expand_dims(array, axis=0), verbose=0).reshape(-1)[0])


def class_text(score):
    return 1 if score >= THRESHOLD else 0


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

elif st.session_state.page == "Tester plusieurs photos":
    section_header(
        "ESPACE DE TEST",
        "Détection et classement automatiques",
        "Importe une image contenant une ou plusieurs photos. DermaAI tente de repérer automatiquement les panneaux, sans demander de lignes ni de colonnes."
    )

    st.markdown("""
    <div class="panel panel-accent">
      <div class="section-kicker">ANALYSE AUTOMATIQUE</div>
      <h3>Une image, plusieurs photos</h3>
      <p>Le système recherche les contours des photos, estime leur nombre, les découpe puis les transmet une par une au CNN.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Importer une image (JPG, JPEG ou PNG)",
        type=["jpg", "jpeg", "png"],
        key="dermaai_auto_upload"
    )

    if uploaded_file is not None:
        try:
            raw = uploaded_file.getvalue()
            composite = Image.open(uploaded_file).convert("RGB")
            signature = hashlib.md5(raw).hexdigest()

            st.markdown('<div class="section-kicker">IMAGE IMPORTÉE</div>', unsafe_allow_html=True)
            st.image(composite, caption=f"Image originale · {composite.width} × {composite.height} pixels", use_container_width=True)

            with st.spinner("Recherche automatique des photos..."):
                detected, detection_message = detect_photos(composite)

            if detected:
                st.success(f"{len(detected)} zone(s) photo détectée(s). Vérifie l'aperçu avant le classement.")
                preview_cols = st.columns(min(4, len(detected)), gap="small")
                for i, crop in enumerate(detected):
                    with preview_cols[i % len(preview_cols)]:
                        st.image(crop, caption=f"Photo détectée {i + 1}", use_container_width=True)

                st.caption("La détection par contours est une estimation : vérifie que chaque aperçu correspond à une photo entière.")
                if st.button("Classer automatiquement toutes les photos", type="primary", use_container_width=True):
                    try:
                        model = load_model()
                        if model is None:
                            st.error("Modèle introuvable. Vérifie que 'cnn_dermatoscopie (1).keras' est à côté de app.py.")
                        else:
                            with st.spinner(f"Classification de {len(detected)} photo(s)..."):
                                scores = [predict_one(model, crop) for crop in detected]
                            st.session_state["auto_photo_results"] = {
                                "signature": signature,
                                "scores": scores,
                                "count": len(detected)
                            }
                    except Exception as error:
                        st.error("Erreur pendant la classification.")
                        st.code(str(error))

                results = st.session_state.get("auto_photo_results")
                if results and results.get("signature") == signature and results.get("count") == len(detected):
                    scores = results["scores"]
                    classes = [class_text(s) for s in scores]
                    st.markdown("---")
                    st.markdown('<div class="section-kicker">RÉSULTATS</div>', unsafe_allow_html=True)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Photos détectées", len(detected))
                    m2.metric("Classe 0", classes.count(0))
                    m3.metric("Classe 1", classes.count(1))

                    result_cols = st.columns(min(3, len(detected)), gap="medium")
                    for i, (crop, score, predicted) in enumerate(zip(detected, scores, classes)):
                        with result_cols[i % len(result_cols)]:
                            st.markdown('<div class="result-card">', unsafe_allow_html=True)
                            st.image(crop, caption=f"Photo {i + 1}", use_container_width=True)
                            st.metric("Score de sortie", f"{score * 100:.2f} %")
                            st.metric("Classe", f"Classe {predicted}")
                            if predicted == 1:
                                st.warning("MEL / BCC / AKIEC")
                            else:
                                st.success("NV / BKL / DF / VASC")
                            st.markdown('</div>', unsafe_allow_html=True)

                    summary = pd.DataFrame([
                        {
                            "Photo": i + 1,
                            "Score du modèle": f"{score * 100:.2f} %",
                            "Classe prédite": f"Classe {predicted}"
                        }
                        for i, (score, predicted) in enumerate(zip(scores, classes))
                    ])
                    st.markdown("#### Tableau récapitulatif")
                    st.dataframe(summary, use_container_width=True, hide_index=True)
            else:
                st.warning(detection_message or "Aucune photo distincte détectée automatiquement.")
                st.info(
                    "Conseil : utilise un montage où les contours des photos sont visibles. "
                    "Si les images sont collées sans frontière visuelle, se chevauchent ou sont fondues dans un arrière-plan similaire, "
                    "un détecteur automatique ne peut pas toujours savoir où commence chaque photo."
                )
                if st.button("Traiter l'image entière comme une seule photo", use_container_width=True):
                    model = load_model()
                    if model is None:
                        st.error("Modèle introuvable. Vérifie le fichier .keras.")
                    else:
                        score = predict_one(model, composite)
                        st.metric("Score de sortie", f"{score * 100:.2f} %")
                        st.metric("Classe prédite", f"Classe {class_text(score)}")
                        st.warning("Cette option classe l'image entière : elle ne sépare pas les photos qu'elle pourrait contenir.")
        except Exception as error:
            st.error("Impossible de lire cette image.")
            st.code(str(error))

    st.warning(
        "Prototype académique. La détection automatique dépend des contours et de la qualité du montage ; "
        "elle n'est pas garantie pour toutes les images. Le CNN classe chaque zone détectée en classe 0 "
        "(NV, BKL, DF, VASC) ou classe 1 (MEL, BCC, AKIEC). Le score n'est pas une probabilité médicale validée "
        "et le résultat ne constitue pas un diagnostic."
    )

st.markdown("---")
st.markdown("""
<div style="text-align:center;padding:12px 0 4px">
  <div style="color:#dceaf5;font-weight:800;letter-spacing:.04em">🔬 DERMAAI PREMIUM</div>
  <div style="color:#819bb2;font-size:.78rem">Medical Artificial Intelligence · Projet académique de Deep Learning</div>
</div>
""", unsafe_allow_html=True)

import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
from PIL import Image
from pathlib import Path
import hashlib

# =========================================================
# DERMAAI PREMIUM — détection multi-méthodes
# Détecte les séparations visibles (bandes claires/sombres),
# puis utilise les contours comme méthode complémentaire.
# Limite : deux photos sans frontière visuelle ne peuvent pas
# toujours être séparées automatiquement sans modèle spécialisé.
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


def _merge_intervals(intervals, max_gap=2):
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1] + max_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def _find_separator_bands(rgb, axis):
    """
    Repère les bandes presque uniformes traversant l'image.
    axis=0 cherche des séparations horizontales (lignes),
    axis=1 cherche des séparations verticales (colonnes).
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 35, 100)

    if axis == 0:
        edge_rate = np.mean(edges > 0, axis=1)
        # np.diff réduit la dimension de 1 ; on complète le profil
        # pour obtenir exactement une valeur par ligne de l'image.
        variation = np.mean(np.abs(np.diff(gray.astype(np.float32), axis=0)), axis=1)
        if len(variation) == 0:
            variation = np.zeros(h, dtype=np.float32)
        else:
            variation = np.pad(variation, (0, max(0, h - len(variation))), mode="edge")[:h]
        length = h
        min_band = max(3, int(h * 0.004))
        min_segment = int(h * 0.10)
        cross = w
    else:
        edge_rate = np.mean(edges > 0, axis=0)
        # Même correction pour le profil des colonnes.
        variation = np.mean(np.abs(np.diff(gray.astype(np.float32), axis=1)), axis=0)
        if len(variation) == 0:
            variation = np.zeros(w, dtype=np.float32)
        else:
            variation = np.pad(variation, (0, max(0, w - len(variation))), mode="edge")[:w]
        length = w
        min_band = max(3, int(w * 0.004))
        min_segment = int(w * 0.10)
        cross = h

    # Une séparation doit être peu texturée et peu contrastée sur une grande largeur.
    smooth = (edge_rate < 0.012) & (variation < 7.5)
    # Ne pas prendre les bords extérieurs de l'image.
    margin = max(2, int(length * 0.015))
    smooth[:margin] = False
    smooth[length-margin:] = False

    bands = []
    indices = np.where(smooth)[0]
    if len(indices):
        runs = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
        for run in runs:
            if len(run) >= min_band:
                a, b = int(run[0]), int(run[-1]) + 1
                if a > margin and b < length - margin:
                    bands.append((a, b))

    bands = _merge_intervals(bands, max_gap=2)
    # Écarter les lignes qui ne traversent pas suffisamment l'image via test de régularité.
    return [(a, b) for a, b in bands if (b-a) <= max(30, int(length * 0.04)) and cross >= min_segment]


def _split_by_separators(rgb):
    h, w = rgb.shape[:2]
    horizontal = _find_separator_bands(rgb, axis=0)
    vertical = _find_separator_bands(rgb, axis=1)

    # Les séparations les plus nettes sont appliquées d'abord.
    ycuts = [int((a+b)//2) for a, b in horizontal]
    xcuts = [int((a+b)//2) for a, b in vertical]

    ybounds = [0] + ycuts + [h]
    xbounds = [0] + xcuts + [w]
    pieces = []
    min_area = h * w * 0.012

    for yi in range(len(ybounds)-1):
        for xi in range(len(xbounds)-1):
            x1, x2 = xbounds[xi], xbounds[xi+1]
            y1, y2 = ybounds[yi], ybounds[yi+1]
            # Retirer la bande séparatrice et un petit bord autour.
            if xi > 0:
                x1 = min(x2, x1 + 2)
            if xi < len(xbounds)-2:
                x2 = max(x1, x2 - 2)
            if yi > 0:
                y1 = min(y2, y1 + 2)
            if yi < len(ybounds)-2:
                y2 = max(y1, y2 - 2)
            if (x2-x1) * (y2-y1) >= min_area and (x2-x1) >= 40 and (y2-y1) >= 40:
                pieces.append((x1, y1, x2, y2))

    # Cette méthode ne suffit que si une séparation réelle est trouvée.
    if (len(ycuts) + len(xcuts)) > 0 and len(pieces) > 1:
        return pieces
    return []


def _contour_boxes(rgb):
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    image_area = h * w
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cw * ch
        if area < image_area * 0.012:
            continue
        if cw < w * 0.07 or ch < h * 0.07:
            continue
        if cw > w * 0.98 and ch > h * 0.98:
            continue
        ratio = cw / max(ch, 1)
        if not 0.18 <= ratio <= 5.5:
            continue
        boxes.append((x, y, x+cw, y+ch, area))

    boxes.sort(key=lambda b: b[4], reverse=True)
    kept = []
    for box in boxes:
        x1, y1, x2, y2, area = box
        duplicate = False
        for other in kept:
            ox1, oy1, ox2, oy2, oarea = other
            ix1, iy1 = max(x1, ox1), max(y1, oy1)
            ix2, iy2 = min(x2, ox2), min(y2, oy2)
            inter = max(0, ix2-ix1) * max(0, iy2-iy1)
            if min(area, oarea) and inter / min(area, oarea) > 0.80:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)

    kept.sort(key=lambda b: (b[1], b[0]))
    return [(x1, y1, x2, y2) for x1, y1, x2, y2, _ in kept]


def detect_photos(pil_image):
    """
    Détection en deux étapes :
    1) séparations claires/sombres entre panneaux ;
    2) contours rectangulaires si aucune séparation fiable n'est trouvée.
    Renvoie les crops et un message de méthode.
    """
    rgb = np.array(pil_image.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = min(1.0, 1800 / max(h, w))
    work = cv2.resize(rgb, (max(1, int(w*scale)), max(1, int(h*scale))),
                      interpolation=cv2.INTER_AREA) if scale < 1 else rgb.copy()
    wh, ww = work.shape[:2]

    boxes = _split_by_separators(work)
    method = "séparations visibles"
    if not boxes:
        boxes = _contour_boxes(work)
        method = "contours rectangulaires"

    # Ne pas prendre l'image complète comme une photo détectée parmi d'autres.
    if len(boxes) == 1:
        x1, y1, x2, y2 = boxes[0]
        if (x2-x1)*(y2-y1) > wh*ww*0.78:
            return [], "Aucune séparation fiable : l'image peut contenir une seule photo ou un montage sans frontière détectable."

    crops = []
    for x1, y1, x2, y2 in boxes:
        left = max(0, int(x1 / scale))
        top = max(0, int(y1 / scale))
        right = min(w, int(x2 / scale))
        bottom = min(h, int(y2 / scale))
        if right-left >= 40 and bottom-top >= 40:
            crops.append(pil_image.convert("RGB").crop((left, top, right, bottom)))

    if not crops:
        return [], "Aucune séparation ou zone rectangulaire suffisamment fiable n'a été détectée."
    return crops, f"Méthode utilisée : {method}."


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
        "Importe une image contenant une ou plusieurs photos. DermaAI recherche les séparations visibles puis les contours, sans demander de lignes ni de colonnes."
    )
    st.markdown("""
    <div class="panel panel-accent">
      <div class="section-kicker">ANALYSE AUTOMATIQUE</div>
      <h3>Une image, plusieurs photos</h3>
      <p>Le détecteur tente de repérer les frontières entre photos, de les découper et de les transmettre séparément au CNN.</p>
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

            with st.spinner("Analyse des séparations et des contours..."):
                detected, detection_message = detect_photos(composite)

            if detected:
                st.success(f"{len(detected)} zone(s) détectée(s). {detection_message}")
                preview_cols = st.columns(min(4, len(detected)), gap="small")
                for i, crop in enumerate(detected):
                    with preview_cols[i % len(preview_cols)]:
                        st.image(crop, caption=f"Zone {i+1}", use_container_width=True)

                st.caption("Vérifie visuellement que chaque zone correspond à une photo entière avant de lancer le classement.")
                if st.button("Classer automatiquement toutes les photos", type="primary", use_container_width=True):
                    try:
                        model = load_model()
                        if model is None:
                            st.error("Modèle introuvable. Vérifie que 'cnn_dermatoscopie (1).keras' est à côté de app.py.")
                        else:
                            with st.spinner(f"Classification de {len(detected)} zone(s)..."):
                                scores = [predict_one(model, crop) for crop in detected]
                            st.session_state["auto_photo_results"] = {
                                "signature": signature, "scores": scores, "count": len(detected)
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
                            st.image(crop, caption=f"Photo {i+1}", use_container_width=True)
                            st.metric("Score brut du modèle", f"{score*100:.2f} %")
                            st.metric("Classe prédite", f"Classe {predicted}")
                            if predicted == 1:
                                st.warning("MEL / BCC / AKIEC")
                            else:
                                st.success("NV / BKL / DF / VASC")
                            st.markdown('</div>', unsafe_allow_html=True)
                    summary = pd.DataFrame([
                        {"Photo": i+1, "Score brut du modèle": f"{score*100:.2f} %",
                         "Classe prédite": f"Classe {predicted}"}
                        for i, (score, predicted) in enumerate(zip(scores, classes))
                    ])
                    st.markdown("#### Tableau récapitulatif")
                    st.dataframe(summary, use_container_width=True, hide_index=True)
            else:
                st.warning(detection_message or "Aucune photo distincte détectée automatiquement.")
                st.info(
                    "Le détecteur fonctionne seulement si une frontière est visible : espace blanc/noir, bordure ou contour. "
                    "Si les photos se touchent sans frontière identifiable, il peut être impossible de retrouver leurs limites "
                    "avec cette méthode. Dans ce cas, il faut un détecteur entraîné sur des montages annotés."
                )
                if st.button("Classer l'image entière comme une seule photo", use_container_width=True):
                    model = load_model()
                    if model is None:
                        st.error("Modèle introuvable. Vérifie le fichier .keras.")
                    else:
                        score = predict_one(model, composite)
                        st.metric("Score brut du modèle", f"{score*100:.2f} %")
                        st.metric("Classe prédite", f"Classe {class_text(score)}")
                        st.warning("Cette option classe l'image entière et ne sépare pas les photos.")
        except Exception as error:
            st.error("Impossible de lire cette image.")
            st.code(str(error))

    st.warning(
        "Prototype académique. La détection automatique n'est pas garantie pour tous les montages. "
        "Le CNN classe chaque zone détectée en classe 0 (NV, BKL, DF, VASC) ou classe 1 (MEL, BCC, AKIEC). "
        "Le score est une sortie brute du modèle, pas une probabilité médicale validée ni un diagnostic."
    )

st.markdown("---")
st.markdown("""
<div style="text-align:center;padding:12px 0 4px">
  <div style="color:#dceaf5;font-weight:800;letter-spacing:.04em">🔬 DERMAAI PREMIUM</div>
  <div style="color:#819bb2;font-size:.78rem">Medical Artificial Intelligence · Projet académique de Deep Learning</div>
</div>
""", unsafe_allow_html=True)

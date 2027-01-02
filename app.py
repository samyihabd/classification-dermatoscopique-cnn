import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFilter
from io import BytesIO
import base64
from pathlib import Path
import hashlib

# =========================================================
# DERMAAI PREMIUM — détection prudente des montages
# Détecte les séparations visibles (bandes claires/sombres),
# sinon conserve l'image entière.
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
@import url('https://fonts.googleapis.com/css2?family=Lexend:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded');
:root{color-scheme:light;--bg:#f3f7f7;--ink:#10262e;--muted:#4d656d;--petrol:#0b6e75;--deep:#083b45;--line:#d9e6e7}
html,body,.stApp,[class*="css"]{font-family:'Source Sans 3',sans-serif}
.stApp{background:var(--bg);color:var(--ink)}
[data-testid="stHeader"]{background:rgba(243,247,247,.85)}
[data-testid="stHeader"] button *{color:var(--petrol)!important}
[data-testid="stMainBlockContainer"]{max-width:1240px;padding-top:3rem;padding-bottom:2rem}
h1,h2,h3,h4{color:var(--ink)!important;font-family:'Lexend',sans-serif!important;letter-spacing:-.02em}
p,li,label,.stMarkdown,td,th{color:var(--muted)}
.stMarkdown strong{color:var(--ink)}
hr{border-color:var(--line)} footer{visibility:hidden}

[data-testid="stSidebar"]{background:var(--deep)}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] span{color:#e6f4f4!important}
.sidebar-logo{border:1px solid #ffffff2e;border-radius:14px;padding:16px;margin:4px 0 20px}
.brand{color:#fff;font:700 1.5rem 'Lexend',sans-serif}
.sub{color:#8fd8d4;font-size:.62rem;font-weight:700}
.nav-label{color:#8fb9bd;font-size:.72rem;font-weight:700;margin:12px 0 8px 5px}

.stButton>button{min-height:46px;border-radius:10px!important;font-weight:700!important;background:var(--petrol)!important;border:1px solid var(--petrol)!important;transition:transform .2s,box-shadow .2s,background .2s}
.stButton>button *{color:#fff!important}
.stButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 20px rgba(11,110,117,.25)}
[data-testid="stSidebar"] .stButton>button:not([kind="primary"]){background:transparent!important;border-color:transparent!important}
[data-testid="stSidebar"] .stButton>button:not([kind="primary"]):hover{background:#ffffff17!important}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:#fff!important;border-color:#fff!important}
[data-testid="stSidebar"] .stButton>button[kind="primary"] *{color:var(--deep)!important}

.hero{position:relative;overflow:hidden;min-height:340px;padding:44px 350px 40px 44px;border-radius:24px;background:var(--deep);margin-bottom:22px}
.hero h1{font-size:clamp(2.8rem,5vw,4.2rem)!important;margin:0}
.hero h1,.hero h3{color:#fff!important}
.hero p{color:#c4e2e3}
.hero::before,.hero::after{content:"";position:absolute;right:46px;top:calc(50% - 130px);width:260px;height:260px;border-radius:50%}
.hero::after{background:radial-gradient(ellipse 46px 36px at 47% 53%,#3f241c 0 40%,#87503d 70%,transparent 100%),radial-gradient(circle closest-side,#f3cbb8 0 45%,#dfa08a 80%,#041f25 81% 84%,#e9f5f5 85%)}
.hero::before{z-index:1;background:repeating-conic-gradient(#083b45 0 1deg,transparent 1deg 6deg);-webkit-mask:radial-gradient(circle closest-side,transparent 89%,#000 90%);mask:radial-gradient(circle closest-side,transparent 89%,#000 90%);animation:spin 90s linear infinite}
.eyebrow,.section-kicker{color:var(--petrol);font-size:.85rem;font-weight:700}
.hero .eyebrow{color:#8fd8d4}
.tag{display:inline-block;color:#fff;border:1px solid #ffffff45;border-radius:99px;padding:5px 12px;margin:4px;font-size:.8rem;font-weight:600}

.panel,.lesion,.stat-card,[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:12px}
.panel-accent{border-left:4px solid var(--petrol)}
.stat-value{color:var(--petrol);font:700 2rem 'Lexend',sans-serif}
.stat-label{color:var(--muted)}
.panel,.lesion,.stat-card{transition:translate .25s,box-shadow .25s,border-color .25s}
.panel:hover,.lesion:hover,.stat-card:hover{translate:0 -3px;border-color:var(--petrol);box-shadow:0 12px 28px rgba(8,59,69,.12)}
[data-testid="stMetric"]{padding:14px}
[data-testid="stMetricLabel"] *{color:var(--muted)!important}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] *{color:var(--petrol)!important}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin:12px 0 20px}
.lesion{border-top:4px solid var(--c);margin:0}
.ms{font-family:'Material Symbols Rounded';font-style:normal;line-height:1;display:inline-block}
.lesion>.ms{color:var(--c);font-size:2rem}
.badge{color:var(--c);border:1px solid var(--c);border-radius:99px;padding:3px 10px;font-size:.78rem;font-weight:700}
.gauge{position:relative;height:10px;border-radius:99px;background:#e0eced;margin:8px 0 4px}
.gauge i{display:block;height:100%;border-radius:99px;background:var(--c);width:var(--w);animation:fill 1.2s ease}
.gauge b{position:absolute;left:40%;top:-3px;width:2px;height:16px;background:var(--ink)}

[data-testid="stFileUploader"]{background:#fff;border:2px dashed #8fbfc2;border-radius:14px;padding:14px}
[data-testid="stFileUploader"] section{background:var(--bg)}
[data-testid="stFileUploader"] :is(label,p,small,span){color:var(--ink)!important}
[data-testid="stFileUploader"] button{background:var(--petrol)!important;border-color:var(--petrol)!important}
[data-testid="stFileUploader"] button *{color:#fff!important}
button[data-baseweb="tab"] *,[data-testid="stTab"] *,[data-testid="stExpander"] summary *,[data-testid="stSpinner"] *,[data-testid="stAlert"] *{color:var(--ink)!important}
[data-testid="stCaptionContainer"] *{color:var(--muted)!important}
[data-testid="stImage"] img{border-radius:12px}

@keyframes rise{from{opacity:0;transform:translateY(14px)}}
@keyframes fill{from{width:0}}
@keyframes spin{to{transform:rotate(360deg)}}
.hero,.panel,.lesion,.stat-card,[data-testid="stImage"]{animation:rise .5s ease backwards}
@media (max-width:900px){.hero{padding:28px;min-height:0}.hero::before,.hero::after{display:none}}
@media (prefers-reduced-motion:reduce){.hero,.hero::before,.panel,.lesion,.stat-card,.gauge i,.stButton>button,[data-testid="stImage"]{animation:none!important;transition:none!important}}

:root{color-scheme:dark;--bg:#04101f;--ink:#f2f8ff;--muted:#b9cee2;--petrol:#35d6f5;--deep:#061a30;--line:rgba(80,210,255,.28)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{border-right:1px solid var(--line)}
.panel,.lesion,.stat-card,[data-testid="stMetric"],[data-testid="stFileUploader"]{background:rgba(7,27,50,.76);backdrop-filter:blur(10px);box-shadow:inset 0 0 24px rgba(53,214,245,.09)}
.panel:hover,.lesion:hover,.stat-card:hover{box-shadow:0 0 26px rgba(53,214,245,.3)}
[data-testid="stFileUploader"]{border-color:var(--petrol)}
[data-testid="stFileUploader"] section{background:rgba(4,16,31,.8)}
.stButton>button{background:linear-gradient(110deg,#0a6f8f,#1766ad)!important;border-color:var(--petrol)!important}
[data-testid="stFileUploader"] button{background:#0a6f8f!important}
.hero{max-width:64%;min-height:0;padding:44px;background:rgba(6,28,52,.66);border:1px solid var(--line);backdrop-filter:blur(8px);box-shadow:0 0 40px rgba(53,214,245,.18)}
.hero::before,.hero::after{display:none}
.gauge{background:#0d2742}
@media (max-width:900px){.hero{max-width:100%;padding:26px}.stApp{background-size:150% auto!important}}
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


# Zone de l'image utilisée par page (gauche, haut, droite, bas) et couleur d'accent
FONDS = {
    "Accueil": ((0.013, 0.014, 0.260, 0.490), "#35d6f5"),
    "Guide des lésions": ((0.529, 0.653, 0.698, 0.910), "#54e0d0"),
    "Présentation du CNN": ((0.524, 0.158, 0.885, 0.410), "#6da8ff"),
    "Résultats expérimentaux": ((0.212, 0.650, 0.492, 0.990), "#3fe6ff"),
    "Tester plusieurs photos": ((0.781, 0.515, 0.986, 0.700), "#7ad7ff"),
}


@st.cache_data
def fond_page(box):
    image = load_dashboard()
    if image is None:
        return ""
    w, h = image.size
    crop = image.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    crop = crop.resize((1100, round(1100 * crop.height / crop.width)), Image.LANCZOS)
    # Bords fondus dans le bleu nuit pour éviter un rectangle visible
    m = int(0.12 * min(crop.size))
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).rectangle((m, m, crop.width - m, crop.height - m), fill=170)
    mask = mask.filter(ImageFilter.GaussianBlur(m / 2))
    result = Image.composite(crop, Image.new("RGB", crop.size, (4, 16, 31)), mask)
    buffer = BytesIO()
    result.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def section_header(kicker, title, description=None):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    if description:
        st.write(description)


def _find_separator_bands(region, axis):
    """
    Cherche les bandes de séparation traversant toute la zone
    (axis=0 : horizontales, axis=1 : verticales).
    """
    lines = region if axis == 0 else region.transpose(1, 0, 2)
    lines = lines.astype(np.int16)
    n = lines.shape[0]
    colors = np.median(lines, axis=1).astype(np.int16)
    diff = np.abs(lines - colors[:, None, :]).max(axis=2)
    neutral = (colors.min(axis=1) >= 225) | (colors.max(axis=1) <= 30)
    # Blanc/noir : petite tolérance. Autre couleur : aplat quasi parfait exigé.
    flat = np.where(neutral,
                    (diff <= 18).mean(axis=1) >= 0.985,
                    (diff <= 8).mean(axis=1) >= 0.995)

    bands = []
    i = 0
    while i < n:
        if not flat[i]:
            i += 1
            continue
        j = i + 1
        while j < n and flat[j] and np.abs(colors[j] - colors[i]).max() <= 18:
            j += 1
        # Uniquement une bande intérieure, ni trop fine ni démesurée.
        if i > 0 and j < n and 2 <= j - i <= 0.25 * n:
            color = np.median(colors[i:j], axis=0)
            needed = 0.20 if neutral[i] else 0.70
            # Exiger une rupture nette des deux côtés de la bande.
            sides = (lines[max(0, i - 3):i], lines[j:j + 3])
            if all((np.abs(s - color).max(axis=2) > 30).mean(axis=1).max() >= needed
                   for s in sides):
                bands.append((i, j, color))
        i = j
    return bands


def _split_by_separators(rgb, box=None, bg=None, depth=0):
    """Découpage récursif : les zones obtenues ne se chevauchent jamais."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box or (0, 0, w, h)
    region = rgb[y1:y2, x1:x2]

    if depth < 4 and min(region.shape[:2]) >= 96:
        for axis in (0, 1):
            bands = _find_separator_bands(region, axis)
            if not bands:
                continue
            starts = [0] + [end for _, end, _ in bands]
            ends = [start for start, _, _ in bands] + [region.shape[axis]]
            pieces = []
            for a, b in zip(starts, ends):
                child = (x1, y1 + a, x2, y1 + b) if axis == 0 else (x1 + a, y1, x1 + b, y2)
                pieces += _split_by_separators(rgb, child, bands[0][2], depth + 1)
            return pieces
    return [((x1, y1, x2, y2), bg)]


def _trim_background(rgb, box, bg):
    """Retire les marges unies autour d'une photo d'un montage."""
    x1, y1, x2, y2 = box
    content = np.abs(rgb[y1:y2, x1:x2].astype(np.int16) - bg).max(axis=2) > 25
    rows = np.where(content.mean(axis=1) > 0.015)[0]
    cols = np.where(content.mean(axis=0) > 0.015)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return (x1 + int(cols[0]), y1 + int(rows[0]),
            x1 + int(cols[-1]) + 1, y1 + int(rows[-1]) + 1)


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def detect_photos(pil_image):
    """
    Renvoie toujours au moins une image : sans au moins deux photos
    clairement séparées, l'image entière est conservée.
    """
    full = pil_image.convert("RGB")
    rgb = np.array(full)
    h, w = rgb.shape[:2]
    scale = min(1.0, 2000 / max(h, w))
    if scale < 1:
        rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                         interpolation=cv2.INTER_AREA)

    boxes = []
    for box, bg in _split_by_separators(rgb):
        if bg is None:  # aucun séparateur trouvé
            continue
        box = _trim_background(rgb, box, bg)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        background = (np.abs(rgb[y1:y2, x1:x2].astype(np.int16) - bg).max(axis=2) <= 18).mean()
        # Écarter titres, légendes et petits fragments.
        if min(bw, bh) >= 48 and 0.3 <= bw / bh <= 3.4 and background < 0.7:
            boxes.append(box)

    if boxes:
        largest = max(_area(b) for b in boxes)
        boxes = [b for b in boxes if _area(b) >= 0.15 * largest]

    if len(boxes) < 2:
        return [full], "Aucune séparation fiable : l'image entière est traitée comme une seule photo."

    crops = [full.crop(tuple(int(round(v / scale)) for v in b)) for b in boxes]
    return crops, "Méthode utilisée : séparations visibles."


def est_dermatoscopique(image):
    """Filtre approximatif (couleurs et texture) : il ne garantit rien."""
    rgb = np.array(image.convert("RGB").resize((256, 256)))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    visible = v >= 50  # ignore les coins noirs du dermatoscope
    if visible.mean() < 0.35:
        return False
    if ((v >= 235) & (s <= 18)).mean() > 0.30:  # document, dessin, capture
        return False
    peau = ((h <= 25) | (h >= 140)) & (s >= 15) & visible
    if peau.sum() / visible.sum() < 0.70:
        return False
    gris = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    return (cv2.Canny(gris, 50, 150) > 0).mean() <= 0.15


def predict_one(model, image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return float(model.predict(np.expand_dims(array, axis=0), verbose=0).reshape(-1)[0])


def class_text(score):
    return 1 if score >= THRESHOLD else 0


# ---------- Thème animé et guide des lésions ----------

LESIONS = [
    ("NV", 0, "circle", "Nævus mélanocytaire", "Bénin", "Le « grain de beauté » : un amas de mélanocytes, généralement régulier. Tout changement récent justifie un avis médical."),
    ("BKL", 0, "layers", "Kératose bénigne", "Bénin", "Kératose séborrhéique, lentigo solaire ou kératose lichénoïde. Son aspect peut parfois imiter un mélanome."),
    ("DF", 0, "adjust", "Dermatofibrome", "Bénin", "Petit nodule ferme, souvent brunâtre et situé sur les jambes."),
    ("VASC", 0, "water_drop", "Lésion vasculaire", "Généralement bénin", "Angiomes, angiokératomes, granulomes pyogéniques ou petites hémorragies, rouges à violacés."),
    ("MEL", 1, "emergency", "Mélanome", "Cancer", "Cancer des mélanocytes, le plus grave de cette liste car il peut métastaser. Un dépistage précoce est essentiel."),
    ("BCC", 1, "warning", "Carcinome basocellulaire", "Cancer", "Cancer cutané très fréquent, à évolution lente. Il métastase rarement mais détruit les tissus voisins s'il n'est pas traité."),
    ("AKIEC", 1, "sunny", "Kératose actinique et maladie de Bowen", "Précancéreux ou in situ", "Plaques rugueuses liées au soleil. La kératose actinique est précancéreuse ; la maladie de Bowen est un carcinome limité à l'épiderme."),
]


def icon(name):
    return f'<span class="ms">{name}</span>'


def lesion_cards(classe):
    color = "#ff9b85" if classe else "#54e0d0"
    group = [item for item in LESIONS if item[1] == classe]
    cards = "".join(
        f'<div class="lesion" style="--c:{color};animation-delay:{i*90}ms">{icon(ic)}<h4>{code} · {name}</h4><span class="badge">{nature}</span><p>{text}</p></div>'
        for i, (code, _, ic, name, nature, text) in enumerate(group))
    st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)


PAGES = ["Accueil", "Guide des lésions", "Présentation du CNN", "Résultats expérimentaux", "Tester plusieurs photos"]
ICONS = dict(zip(PAGES, [":material/home:", ":material/menu_book:", ":material/neurology:", ":material/monitoring:", ":material/biotech:"]))
if "page" not in st.session_state:
    st.session_state.page = "Accueil"

with st.sidebar:
    st.markdown('<div class="sidebar-logo"><div class="brand">🔬 DermaAI</div><div class="sub">MEDICAL INTELLIGENCE PLATFORM</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-label">ESPACE DE TRAVAIL</div>', unsafe_allow_html=True)
    for page in PAGES:
        active = st.session_state.page == page
        if st.button(page, key="nav_" + page, icon=ICONS[page], type="primary" if active else "secondary", use_container_width=True):
            st.session_state.page = page
            st.rerun()
    st.markdown("---")
    st.caption("Dataset · HAM10000")
    st.caption("Architecture · CNN")
    st.caption("Tâche · Classification binaire")
    st.caption("DERMAAI PREMIUM · 2026")

box, accent = FONDS[st.session_state.page]
uri = fond_page(box)
layer = f'url("{uri}") right center / 62% auto no-repeat fixed,' if uri else ""
st.markdown(f"<style>:root{{--petrol:{accent}}}.stApp{{background:{layer}#04101f}}</style>", unsafe_allow_html=True)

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
    steps_home = [("upload_file", "1. Importer", "Une photo seule ou un montage."),
                  ("crop", "2. Détecter", "Les photos clairement séparées sont découpées."),
                  ("analytics", "3. Classer", "Le CNN évalue chaque photo.")]
    st.markdown('<div class="grid">' + "".join(
        f'<div class="lesion" style="--c:#6da8ff;animation-delay:{i*120}ms">{icon(ic)}<h4>{t}</h4><p>{d}</p></div>'
        for i, (ic, t, d) in enumerate(steps_home)) + '</div>', unsafe_allow_html=True)
    st.info("Projet académique uniquement : les prédictions ne constituent pas un diagnostic médical.")

elif st.session_state.page == "Guide des lésions":
    section_header("COMPRENDRE LES CLASSES", "Guide des lésions", "Les sept catégories de HAM10000, regroupées en deux classes.")
    tab0, tab1 = st.tabs([":material/check_circle: Classe 0 · NV, BKL, DF, VASC", ":material/warning: Classe 1 · MEL, BCC, AKIEC"])
    with tab0:
        lesion_cards(0)
    with tab1:
        lesion_cards(1)
    st.markdown('<div class="panel panel-accent"><h3>Signes à surveiller (ABCDE)</h3><p><b>A</b>symétrie, <b>B</b>ords irréguliers, <b>C</b>ouleur non homogène, <b>D</b>iamètre de plus de 6 mm, <b>E</b>volution. Une plaie qui saigne ou ne cicatrise pas doit aussi être examinée.</p></div>', unsafe_allow_html=True)
    st.warning("Le modèle prédit seulement la classe 0 ou 1, jamais la lésion précise. En cas de doute, consultez un dermatologue, quel que soit le résultat.")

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
        st.markdown(f'<div class="panel"><b style="color:#35d6f5">{number}</b>　<b style="color:white">{title}</b><p>{detail}</p></div>', unsafe_allow_html=True)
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
    st.warning("Ces résultats sont expérimentaux et ne démontrent pas une aptitude au diagnostic médical. Sur ce test, 82 lésions de classe 1 sur 172 n'ont pas été détectées.")

elif st.session_state.page == "Tester plusieurs photos":
    section_header(
        "ESPACE DE TEST",
        "Détection et classement automatiques",
        "Importe une image contenant une ou plusieurs photos. DermaAI recherche les bandes de séparation entre les photos ; sans séparation fiable, l'image est analysée en entier."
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
            composite = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
            signature = hashlib.md5(raw).hexdigest()
            st.markdown('<div class="section-kicker">IMAGE IMPORTÉE</div>', unsafe_allow_html=True)
            st.image(composite, caption=f"Image originale · {composite.width} × {composite.height} pixels", use_container_width=True)

            with st.spinner("Analyse des séparations..."):
                detected, detection_message = detect_photos(composite)

            st.success(f"{len(detected)} zone(s) détectée(s). {detection_message}")
            if len(detected) > 1:
                preview_cols = st.columns(min(4, len(detected)), gap="small")
                for i, crop in enumerate(detected):
                    with preview_cols[i % len(preview_cols)]:
                        st.image(crop, caption=f"Zone {i+1}", use_container_width=True)

            st.caption("Vérifie visuellement que chaque zone correspond à une photo entière avant de lancer le classement.")
            if st.button("Classer automatiquement toutes les photos", type="primary", icon=":material/play_circle:", use_container_width=True):
                try:
                    model = load_model()
                    if model is None:
                        st.error("Modèle introuvable. Vérifie que 'cnn_dermatoscopie (1).keras' est à côté de app.py.")
                    else:
                        with st.spinner(f"Classification de {len(detected)} zone(s)..."):
                            scores = [predict_one(model, crop) if est_dermatoscopique(crop) else None for crop in detected]
                        st.session_state["auto_photo_results"] = {
                            "signature": signature, "scores": scores, "count": len(detected)
                        }
                except Exception as error:
                    st.error("Erreur pendant la classification.")
                    st.code(str(error))

            results = st.session_state.get("auto_photo_results")
            if results and results.get("signature") == signature and results.get("count") == len(detected):
                scores = results["scores"]
                classes = [None if s is None else class_text(s) for s in scores]
                st.markdown("---")
                st.markdown('<div class="section-kicker">RÉSULTATS</div>', unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Photos détectées", len(detected))
                m2.metric("Classe 0", classes.count(0))
                m3.metric("Classe 1", classes.count(1))
                if None in classes:
                    st.warning(f"{classes.count(None)} image(s) non reconnue(s) : aucune classification.")
                result_cols = st.columns(min(3, len(detected)), gap="medium")
                for i, (crop, score, predicted) in enumerate(zip(detected, scores, classes)):
                    with result_cols[i % len(result_cols)]:
                        with st.container(border=True):
                            st.image(crop, caption=f"Photo {i+1}", use_container_width=True)
                            if score is None:
                                st.error("Image non reconnue comme dermatoscopique. Importe une photo de lésion prise au dermatoscope.")
                                continue
                            st.metric("Score brut du modèle", f"{score*100:.2f} %")
                            color = "#ff9b85" if predicted else "#54e0d0"
                            st.markdown(f'<div class="gauge" style="--c:{color};--w:{score*100:.1f}%"><i></i><b></b></div>', unsafe_allow_html=True)
                            st.caption("Repère blanc : seuil de 40 %")
                            st.metric("Classe prédite", f"Classe {predicted}")
                            if predicted == 1:
                                st.warning("MEL / BCC / AKIEC : à faire examiner par un dermatologue.", icon=":material/warning:")
                            else:
                                st.success("NV / BKL / DF / VASC", icon=":material/check_circle:")
                                st.caption("Ne garantit pas que la lésion est bénigne.")
                summary = pd.DataFrame([
                    {"Photo": i+1, "Score brut du modèle": "—" if score is None else f"{score*100:.2f} %",
                     "Classe prédite": "Non reconnue" if score is None else f"Classe {predicted}"}
                    for i, (score, predicted) in enumerate(zip(scores, classes))
                ])
                st.markdown("#### Tableau récapitulatif")
                st.dataframe(summary, use_container_width=True, hide_index=True)
                with st.expander("Que signifient ces classes ?", icon=":material/menu_book:"):
                    for c in sorted(set(classes) - {None}):
                        lesion_cards(c)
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
  <div style="color:#9fb8cf;font-size:.78rem">Medical Artificial Intelligence · Projet académique de Deep Learning</div>
</div>
""", unsafe_allow_html=True)

from pathlib import Path

import sys
src = Path(sys.argv[1] if len(sys.argv) > 1 else 'app.py')
code = src.read_text(encoding='utf-8')

NEW = '''def _find_separator_bands(region, axis):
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


'''

start = code.index('def _merge_intervals(')
end = code.index('def predict_one(')
code = code[:start] + NEW + code[end:]

# L'ancienne branche "aucune détection" devient inutile.
a = code.index('            else:\n                st.warning(detection_message')
b = code.index('        except Exception as error:\n            st.error("Impossible de lire')
code = code[:a] + code[b:]

def swap(old, new):
    global code
    assert code.count(old) == 1, old
    code = code.replace(old, new)

swap('from PIL import Image\n', 'from PIL import Image, ImageOps\n')
swap('# DERMAAI PREMIUM — détection multi-méthodes', '# DERMAAI PREMIUM — détection prudente des montages')
swap("# puis utilise les contours comme méthode complémentaire.", "# sinon conserve l'image entière.")
swap('composite = Image.open(uploaded_file).convert("RGB")',
     'composite = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")')
swap("DermaAI recherche les séparations visibles puis les contours, sans demander de lignes ni de colonnes.",
     "DermaAI recherche les bandes de séparation entre les photos ; sans séparation fiable, l'image est analysée en entier.")
swap('Analyse des séparations et des contours...', 'Analyse des séparations...')
swap('for i, crop in enumerate(detected):',
     'for i, crop in enumerate(detected if len(detected) > 1 else []):')

compile(code, str(src), 'exec')  # vérifie la syntaxe avant d'écrire
backup = src.with_name(src.stem + '_original.py')
backup.write_bytes(src.read_bytes())
src.write_text(code, encoding='utf-8')
print(f"{src} corrigé. Sauvegarde : {backup}")

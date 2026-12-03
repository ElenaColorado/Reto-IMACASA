"""Preprocesamiento ROI de la cacha (empunadura) para IMACASA PC12.

El recorte se calcula SOLO a partir de la imagen (segmentacion de la cacha), sin usar
las cajas de defectos, por lo que tambien sirve para imagenes nuevas en la API.

Uso como libreria (predictor):
    img = load_image(path)                     # RGB uint8, orientacion EXIF aplicada
    roi_img, roi = extract_roi(img)            # recorte vertical de la cacha + parametros
    ... detecciones en roi_img (x0,y0,x1,y1 en pixeles del recorte) ...
    boxes_orig = roi_boxes_to_original(dets, roi)   # cajas en la foto original

Uso por linea de comandos:
    python prep_roi.py ENTRADA_DIR SALIDA_DIR [--json roi_params.json]
"""
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # HEIC opcional
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass

SEG_LONG_SIDE = 1280      # resolucion de trabajo para segmentar
MARGIN_W = 1.35           # margen transversal (bordes y rebabas laterales)
MARGIN_H = 1.15           # margen longitudinal (pomo y union con la hoja)
MIN_AREA, MAX_AREA = 0.01, 0.60
MIN_ELONG = 1.6           # largo/ancho minimo de la cacha
MIN_FILL = 0.25           # area del contorno / area del rectangulo


def load_image(path):
    """Abre JPG/PNG/HEIC y aplica la orientacion EXIF. Devuelve RGB uint8."""
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    return np.asarray(im)


def handle_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    dark = (hsv[..., 2] < 75) & (hsv[..., 1] < 100)                 # cachas negras
    red = ((hsv[..., 0] < 10) | (hsv[..., 0] > 168)) & (hsv[..., 1] > 110) & (hsv[..., 2] > 70)
    m = (dark | red).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    return m


def detect_roi(rgb):
    """Devuelve dict con el rectangulo rotado de la cacha en pixeles de la imagen original."""
    H, W = rgb.shape[:2]
    s = SEG_LONG_SIDE / max(H, W)
    small = cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    m = handle_mask(bgr)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    info = {'W': W, 'H': H, 'ok': False, 'reason': 'sin_componente'}
    if n > 1:
        i = 1 + int(np.argmax(st[1:, 4]))
        area = st[i, 4] / (w * h)
        cnt, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnt, key=cv2.contourArea)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        if rw > rh:
            rw, rh, ang = rh, rw, ang + 90
        fill = cv2.contourArea(c) / max(rw * rh, 1)
        x, y, bw, bh = st[i, :4]
        borders = int(x <= 2) + int(y <= 2) + int(x + bw >= w - 2) + int(y + bh >= h - 2)
        elong = rh / max(rw, 1)
        info.update(area=float(area), elong=float(elong), fill=float(fill), borders=borders)
        if borders >= 2:
            info['reason'] = 'toca_bordes'
        elif not (MIN_AREA <= area <= MAX_AREA):
            info['reason'] = 'area_fuera_de_rango'
        elif elong < MIN_ELONG:
            info['reason'] = 'forma_no_alargada'
        elif fill < MIN_FILL:
            info['reason'] = 'contorno_irregular'
        else:
            info.update(ok=True, reason='ok')
        info.update(cx=cx / s, cy=cy / s, rw=rw * MARGIN_W / s, rh=rh * MARGIN_H / s, angle=float(ang))
    return info


def roi_matrix(info):
    """Matriz afin 2x3 original -> recorte (rota alrededor del centro y traslada)."""
    cx, cy, rw, rh, ang = info['cx'], info['cy'], info['rw'], info['rh'], info['angle']
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += rw / 2 - cx
    M[1, 2] += rh / 2 - cy
    return M


def extract_roi(rgb, allow_fallback=True):
    """Recorta la cacha en vertical. Si la deteccion no es fiable devuelve la imagen completa."""
    info = detect_roi(rgb)
    H, W = rgb.shape[:2]
    if info['ok']:
        M = roi_matrix(info)
        size = (int(round(info['rw'])), int(round(info['rh'])))
        crop = cv2.warpAffine(rgb, M, size, flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        info['mode'] = 'roi'
    elif allow_fallback:
        M = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
        crop = rgb.copy()
        info['mode'] = 'imagen_completa'
    else:
        raise ValueError('ROI no fiable: ' + info['reason'])
    info['M'] = M.tolist()
    info['roi_w'], info['roi_h'] = crop.shape[1], crop.shape[0]
    return crop, info


def _apply(M, pts):
    pts = np.asarray(pts, dtype=np.float64)
    return np.c_[pts, np.ones(len(pts))] @ np.asarray(M).T


def roi_boxes_to_original(boxes, info):
    """boxes: lista de (x0,y0,x1,y1) en pixeles del recorte -> cajas alineadas en la original."""
    Minv = cv2.invertAffineTransform(np.asarray(info['M']))
    out = []
    for x0, y0, x1, y1 in boxes:
        P = _apply(Minv, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        out.append((max(0.0, P[:, 0].min()), max(0.0, P[:, 1].min()),
                    min(float(info['W']), P[:, 0].max()), min(float(info['H']), P[:, 1].max())))
    return out


def original_boxes_to_roi(boxes, info):
    """Inverso: cajas en la original -> recorte (para convertir anotaciones existentes)."""
    out = []
    for x0, y0, x1, y1 in boxes:
        P = _apply(info['M'], [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        out.append((max(0.0, P[:, 0].min()), max(0.0, P[:, 1].min()),
                    min(float(info['roi_w']), P[:, 0].max()), min(float(info['roi_h']), P[:, 1].max())))
    return out


def yolo_to_xyxy(line, w, h):
    c, x, y, bw, bh = map(float, line.split())
    return int(c), ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)


def xyxy_to_yolo(box, w, h, cls=0):
    x0, y0, x1, y1 = box
    return f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def main(argv):
    src, dst = argv[1], argv[2]
    jpath = argv[argv.index('--json') + 1] if '--json' in argv else os.path.join(dst, 'roi_params.json')
    os.makedirs(dst, exist_ok=True)
    params = json.load(open(jpath)) if os.path.exists(jpath) else {}
    for f in sorted(os.listdir(src)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in ('.jpg', '.jpeg', '.png', '.heic') or stem in params:
            continue
        rgb = load_image(os.path.join(src, f))
        crop, info = extract_roi(rgb)
        Image.fromarray(crop).save(os.path.join(dst, stem + '.jpg'), quality=95)
        params[stem] = info
        json.dump(params, open(jpath, 'w'), indent=1)
    print('procesadas', len(params))


if __name__ == '__main__':
    main(sys.argv)

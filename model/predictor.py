"""PC12 mode B: provisional full-image inference for one-class raw YOLO ONNX."""
from pathlib import Path
import numpy as np
from PIL import Image


def letterbox(img, size):
    """Return RGB NCHW float32 and geometry for inverse mapping (no EXIF rotation)."""
    img = img.convert('RGB')
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    left, top = round((size - nw) / 2 - .1), round((size - nh) / 2 - .1)
    canvas = Image.new('RGB', (size, size), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    arr = np.asarray(canvas, dtype=np.float32) / np.float32(255.0)
    tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None])
    return tensor, (w, h, nw / w, nh / h, left, top)


def nms(boxes, scores, iou=.45, limit=300):
    """Greedy single-class NMS on xyxy boxes."""
    order = np.argsort(-scores, kind='stable')
    kept = []
    while order.size and len(kept) < limit:
        i = int(order[0])
        kept.append(i)
        rest = order[1:]
        if not rest.size:
            break
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.maximum(rb - lt, 0).prod(axis=1)
        a = (boxes[i, 2:] - boxes[i, :2]).prod()
        b = (boxes[rest, 2:] - boxes[rest, :2]).prod(axis=1)
        overlap = inter / np.maximum(a + b - inter, 1e-9)
        order = rest[overlap <= iou]
    return kept


def decode(raw, geom, threshold, iou=.45):
    if raw.ndim != 3 or raw.shape[:2] != (1, 5):
        raise ValueError(f'Salida ONNX no soportada: {raw.shape}; esperado [1,5,N]')
    if not np.isfinite(raw).all():
        raise ValueError('El modelo produjo valores no finitos')
    p = raw[0].T
    xy, wh, score = p[:, :2], p[:, 2:4], p[:, 4]
    if np.any((score < -1e-6) | (score > 1.000001)):
        raise ValueError('Se esperaban scores de clase en [0,1]')
    score = np.clip(score, 0, 1)
    boxes = np.concatenate((xy - wh / 2, xy + wh / 2), axis=1)
    w, h, sx, sy, left, top = geom
    original = boxes.copy()
    original[:, [0, 2]] = ((original[:, [0, 2]] - left) / sx).clip(0, w)
    original[:, [1, 3]] = ((original[:, [1, 3]] - top) / sy).clip(0, h)
    valid = (original[:, 2] > original[:, 0]) & (original[:, 3] > original[:, 1])
    max_score = float(score[valid].max()) if valid.any() else 0.0
    ids = np.flatnonzero(valid & (score >= threshold))
    # NMS before clipping, as in conventional YOLO postprocessing.
    kept = nms(boxes[ids], score[ids], iou=iou)
    detections = []
    for j in kept:
        k = ids[j]
        x1, y1, x2, y2 = map(float, original[k])
        detections.append({'bbox': [x1, y1, x2-x1, y2-y1], 'score': float(score[k])})
    # Score heuristic, NOT a calibrated probability of the verdict.
    return {'verdict': 'DEFECTO' if detections else 'OK',
            'confidence': detections[0]['score'] if detections else 1.0-max_score,
            'detections': detections}


class RealPredictor:
    def __init__(self, model_path, threshold=None, iou=.45):
        from onnxruntime import InferenceSession
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f'No se encontro el modelo: {path}')
        if threshold is None:
            from model.loader import load_model_card
            card = load_model_card()
            if card.get('mode') != 'b':
                raise ValueError('Configure model_card.json en modo b antes de activar el predictor real')
            threshold = card['threshold']
        self.threshold, self.iou = float(threshold), float(iou)
        if not 0 < self.threshold <= 1 or not 0 < self.iou <= 1:
            raise ValueError('threshold e iou deben pertenecer a (0,1]')
        self.session = InferenceSession(str(path), providers=['CPUExecutionProvider'])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError('Se requiere ONNX de deteccion con una entrada y una salida')
        shape = inputs[0].shape
        if (len(shape) != 4 or shape[:2] != [1, 3] or not isinstance(shape[2], int)
                or shape[2] <= 0 or shape[2] != shape[3] or inputs[0].type != 'tensor(float)'):
            raise ValueError(f'Entrada ONNX no soportada: {shape}')
        if len(outputs[0].shape) != 3 or outputs[0].shape[:2] != [1, 5]:
            raise ValueError(f'Salida ONNX no soportada: {outputs[0].shape}')
        self.size = shape[2]
        self.input_name = inputs[0].name

    def predict(self, img):
        tensor, geom = letterbox(img, self.size)
        raw = self.session.run(None, {self.input_name: tensor})[0]
        return decode(raw, geom, self.threshold, self.iou)

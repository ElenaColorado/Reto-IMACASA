"""Provisional ONNX smoke test on validation images only, not a quality evaluation."""
import argparse
import json
from pathlib import Path
from PIL import Image
from model.predictor import RealPredictor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx', required=True)
    p.add_argument('--threshold', type=float, required=True)
    a = p.parse_args()
    predictor = RealPredictor(a.onnx, threshold=a.threshold)
    root = Path(__file__).resolve().parents[1]
    images = root / 'data/processed/images/val'
    labels = root / 'data/processed/labels/val'
    selected = {}
    for path in sorted(images.iterdir()):
        if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            continue
        actual = 'DEFECTO' if (labels / (path.stem + '.txt')).read_text().strip() else 'OK'
        selected.setdefault(actual, path)
    if len(selected) != 2:
        raise RuntimeError('Se necesitan ejemplos positivos y negativos de validacion')
    for actual, path in selected.items():
        with Image.open(path) as source:
            img = source.convert('RGB')
        w, h = img.size
        out = predictor.predict(img)
        assert out['verdict'] in {'OK', 'DEFECTO'} and 0 <= out['confidence'] <= 1
        assert bool(out['detections']) == (out['verdict'] == 'DEFECTO')
        for det in out['detections']:
            x, y, bw, bh = det['bbox']
            assert 0 <= x < w and 0 <= y < h and bw > 0 and bh > 0
            assert x + bw <= w + 1e-4 and y + bh <= h + 1e-4
            assert 'label' not in det and 0 <= det['score'] <= 1
        print(path.name, '| etiqueta preliminar:', actual, '| prediccion:', out['verdict'],
              '| cajas:', len(out['detections']))
        print(json.dumps({**out, 'detections': out['detections'][:3], 'image_size': [w, h]}, indent=2))
    print('SMOKE OK: contrato interno y geometria. NO acredita calidad del detector.')


if __name__ == '__main__':
    main()

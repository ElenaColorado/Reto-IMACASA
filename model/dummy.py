from PIL import ImageStat


class DummyPredictor:
    """Predictor falso pero determinista, con la interfaz C2 de la guía."""

    def predict(self, img):
        w, h = img.size
        brillo = ImageStat.Stat(img.convert("L")).mean[0] / 255
        defecto = brillo < 0.5  # regla falsa pero determinista
        det = (
            [{"bbox": [w // 3, h // 3, w // 4, h // 4], "score": 0.8, "label": "defecto"}]
            if defecto
            else []
        )
        return {
            "verdict": "DEFECTO" if defecto else "OK",
            "confidence": 0.8,
            "detections": det,
        }
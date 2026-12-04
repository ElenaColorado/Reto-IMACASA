"""Export a trusted, trained one-class YOLOv8/YOLO11 checkpoint for CPU inference."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--imgsz', type=int, required=True)
    a = p.parse_args()
    src, dst = a.weights.resolve(), a.output.resolve()
    if not src.is_file() or src.suffix.lower() != '.pt':
        p.error('Se requiere un checkpoint .pt existente')
    if dst.suffix.lower() != '.onnx' or dst.exists():
        p.error('El destino debe ser un .onnx nuevo (no se sobrescribe)')
    if a.imgsz <= 0 or a.imgsz % 32:
        p.error('imgsz debe ser positivo y multiplo de 32')
    from ultralytics import YOLO
    from onnxruntime import InferenceSession
    import onnx
    with TemporaryDirectory(prefix='pc12_export_') as tmp:
        local = Path(tmp) / 'model.pt'
        shutil.copy2(src, local)
        model = YOLO(str(local))
        if model.task != 'detect' or len(model.names) != 1:
            raise ValueError('Solo se admite deteccion de una clase')
        exported = Path(model.export(format='onnx', imgsz=a.imgsz, batch=1,
                                     device='cpu', dynamic=False, half=False,
                                     simplify=False, opset=17, nms=False))
        onnx.checker.check_model(str(exported))
        session = InferenceSession(str(exported), providers=['CPUExecutionProvider'])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 3, a.imgsz, a.imgsz]:
            raise ValueError(f'Entrada ONNX inesperada: {inputs[0].shape}')
        if len(outputs) != 1 or len(outputs[0].shape) != 3 or outputs[0].shape[:2] != [1, 5]:
            raise ValueError('Salida inesperada; se requiere [1,5,N] sin NMS')
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('xb') as out, exported.open('rb') as inp:
            shutil.copyfileobj(inp, out)
        print('ONNX:', dst)
        print('Entrada:', inputs[0].shape, 'Salida:', outputs[0].shape)
        print('CPUExecutionProvider: OK')


if __name__ == '__main__':
    main()

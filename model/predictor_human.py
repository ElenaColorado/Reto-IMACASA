"""PC12 B, full-image YOLO11n ONNX, fixed 960 letterbox."""
import io
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

SIZE = 960
THRESHOLD = .20
NMS_IOU = .45


def prepare(img):
    """Reproduce human_v1 dataset creation on a raw oriented image."""
    img = ImageOps.exif_transpose(img).convert('RGB')
    img.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=95, subsampling=0)
    buf.seek(0)
    with Image.open(buf) as im:
        return im.convert('RGB')


def letterbox(img):
    w, h = img.size
    r = min(SIZE / w, SIZE / h)
    nw, nh = max(1, round(w*r)), max(1, round(h*r))
    left, top = round((SIZE-nw)/2-.1), round((SIZE-nh)/2-.1)
    a = np.asarray(img.convert('RGB'))
    a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)
    a = cv2.copyMakeBorder(a, top, SIZE-nh-top, left, SIZE-nw-left,
                           cv2.BORDER_CONSTANT, value=(114,114,114))
    return np.ascontiguousarray(a.transpose(2,0,1)[None],dtype=np.float32)/255., (w,h,r,left,top)


def decode(raw, geom, threshold=THRESHOLD, iou=NMS_IOU):
    if raw.ndim != 3 or raw.shape[:2] != (1,5) or not np.isfinite(raw).all():
        raise ValueError(f'Unexpected YOLO output {raw.shape}')
    p = raw[0].T
    score = p[:,4]
    if np.any((score < -1e-6) | (score > 1.000001)):
        raise ValueError('Invalid scores')
    score = np.clip(score,0,1)
    boxes = np.concatenate((p[:,:2]-p[:,2:4]/2,p[:,:2]+p[:,2:4]/2),axis=1)
    w,h,r,left,top = geom
    original = boxes.copy()
    original[:,[0,2]] = ((original[:,[0,2]]-left)/r).clip(0,w)
    original[:,[1,3]] = ((original[:,[1,3]]-top)/r).clip(0,h)
    valid = (original[:,2]>original[:,0]) & (original[:,3]>original[:,1])
    maxscore = float(score[valid].max()) if valid.any() else 0.
    ids=np.flatnonzero(score>threshold)
    order=ids[np.argsort(-score[ids],kind='stable')]
    kept=[]
    while len(order) and len(kept)<300:
        k=int(order[0]); kept.append(k); rest=order[1:]
        lt=np.maximum(boxes[k,:2],boxes[rest,:2]); rb=np.minimum(boxes[k,2:],boxes[rest,2:])
        inter=np.maximum(rb-lt,0).prod(axis=1)
        area=(boxes[k,2:]-boxes[k,:2]).prod()
        area2=(boxes[rest,2:]-boxes[rest,:2]).prod(axis=1)
        order=rest[inter/np.maximum(area+area2-inter,1e-9)<=iou]
    det=[]
    for k in kept:
        if not valid[k]: continue
        x,y,x2,y2=map(float,original[k]); det.append({'bbox':[x,y,x2-x,y2-y],'score':float(score[k])})
    return {'verdict':'DEFECTO' if det else 'OK','confidence':det[0]['score'] if det else 1-maxscore,'detections':det}


class HumanPredictor:
    def __init__(self, model_path, threshold=THRESHOLD, iou=NMS_IOU):
        from onnxruntime import InferenceSession
        self.threshold,self.iou=float(threshold),float(iou)
        self.session=InferenceSession(str(Path(model_path)),providers=['CPUExecutionProvider'])
        inp=self.session.get_inputs()[0]
        if inp.shape != [1,3,SIZE,SIZE] or inp.type != 'tensor(float)':
            raise ValueError(f'Unexpected input {inp.shape} {inp.type}')
        self.input_name=inp.name

    def predict_prepared(self,img):
        tensor,geom=letterbox(img)
        raw=self.session.run(None,{self.input_name:tensor})[0]
        return decode(raw,geom,self.threshold,self.iou)

    def predict(self,img):
        img=ImageOps.exif_transpose(img).convert('RGB')
        w,h=img.size
        ready=prepare(img)
        out=self.predict_prepared(ready)
        sx,sy=w/ready.width,h/ready.height
        for d in out['detections']:
            x,y,bw,bh=d['bbox']; d['bbox']=[x*sx,y*sy,bw*sx,bh*sy]
        return out

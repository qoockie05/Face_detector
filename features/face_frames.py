import cv2 
from insightface.app import FaceAnalysis
from pathlib import Path
from tqdm import tqdm

_detector = None

def get_detector():
    """Detektor twarzy"""
    # zmienna wewnętrzna - nie do ruszenia spoza pliku
    global _detector
    if _detector is None:
        _detector = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"])
        _detector.prepare(ctx_id=-1, det_size=(320, 320))
    return _detector

# generator klatek

def iter_frames(video_path):
    """Szuka twarzy na klatkach filmu, klatki bez twarzy nie są pomijane"""
    detector = get_detector()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Nie mogę otworzyć filmu: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    progress = tqdm(total=total, desc=Path(video_path).name, unit="kl", leave=False)

    frame_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:  # koniec filmu
                break
            faces = detector.get(frame_bgr)
            if faces:
                best = max(faces, key=lambda f: f.det_score)
                bbox = best.bbox.astype(int) # [x1, y1, x2, y2]
            else:
                bbox = None
            yield frame_idx, frame_bgr, bbox
            frame_idx += 1
            progress.update(1)
    finally:
        progress.close()
        cap.release()


def crop_face(frame_bgr, bbox, size=256, margin=0.0, gray=True):
    """Wycina kwadrat z twarzą i go skaluje"""
    if bbox is None:
        return None

    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2 # środek twarzy
    side = int(max(x2 - x1, y2 - y1) * (1 + margin)) # bok kwadratu

    h, w = frame_bgr.shape[:2]
    left = max(cx - side // 2, 0)# nie wychodzimy poza klatkę
    top = max(cy - side // 2, 0)
    right = min(left + side, w)
    bottom = min(top + side, h)

    crop = frame_bgr[top:bottom, left:right] # najpierw wiersze potem kolumny
    if gray:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
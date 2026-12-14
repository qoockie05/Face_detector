import cv2 
from insightface.app import FaceAnalysis

_detector = None

def get_detector():
    # zmienna wewnętrzna - nie do ruszenia spoza pliku
    global _detector
    if _detector is None:
        _detector = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"])
        _detector.prepare(ctx_id=-1, det_size=(640, 640))
    return _detector

# generator klatek

def iter_frames(video_path):
    detector = get_detector()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Nie mogę otworzyć filmu: {video_path}")

    frame_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:  # koniec filmu
                break
            faces = detector.get(frame_bgr)
            if faces:
                best = max(faces, key=lambda f: f.det_score)
                bbox = best.bbox.astype(int)  # [x1, y1, x2, y2]
            else:
                bbox = None
            yield frame_idx, frame_bgr, bbox
            frame_idx += 1
    finally:
        cap.release()
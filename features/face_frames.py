import os
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from tqdm import tqdm

DET_SIZE = 320  # rozmiar, do którego detektor zmniejsza klatkę przed szukaniem twarzy

_detector = None


def get_detector():
    """Detektor twarzy InsightFace (tylko wykrywanie, CPU), tworzony raz przy pierwszym użyciu."""
    # zmienna wewnętrzna - nie do ruszenia spoza pliku
    global _detector
    if _detector is None:
        _detector = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"])
        _detector.prepare(ctx_id=-1, det_size=(DET_SIZE, DET_SIZE))
    return _detector


def _cache_path(video_path):
    """Ścieżka pliku z zapamiętanymi ramkami twarzy: podfolder .cache obok filmu.

    W nazwie jest rozmiar i data zmiany filmu oraz DET_SIZE, więc po podmianie
    filmu albo zmianie detektora ramki policzą się od nowa, a stare nie zostaną użyte.
    """
    video = Path(video_path)
    stat = video.stat()
    name = f"{video.stem}_{stat.st_size}_{stat.st_mtime_ns}_det{DET_SIZE}.npy"
    return video.parent / ".cache" / name


def _save_cache(cache_file, bboxes):
    """Zapisuje ramki (wiersz [-1,-1,-1,-1] = brak twarzy) najpierw do pliku tymczasowego, potem podmienia."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    rows = [[-1, -1, -1, -1] if b is None else list(b) for b in bboxes]
    tmp = cache_file.with_name(cache_file.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, np.array(rows, dtype=np.int32).reshape(-1, 4))
    os.replace(tmp, cache_file)  # podmiana na raz: przerwanie w trakcie nie zostawi uszkodzonego pliku


def iter_frames(video_path, use_cache=True):
    """Przechodzi po wszystkich klatkach filmu i szuka na nich twarzy.

    Zwraca (generator) krotki (frame_idx, frame_bgr, bbox):
    - frame_idx: numer klatki od 0,
    - frame_bgr: cała klatka (wys, szer, 3), kolory BGR,
    - bbox: [x1, y1, x2, y2] najpewniejszej twarzy albo None, gdy jej brak.
    Klatki bez twarzy nie są pomijane, żeby numeracja zgadzała się z filmem.

    use_cache=True: ramki twarzy z pierwszego pełnego przejścia są zapisywane
    w data/.../.cache/ (poza repo) i przy kolejnych uruchomieniach detektor jest pomijany.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Nie mogę otworzyć filmu: {video_path}")

    cache_file = _cache_path(video_path)
    cached = np.load(cache_file) if use_cache and cache_file.exists() else None
    detector = get_detector() if cached is None else None  # detektor ładujemy tylko, gdy jest potrzebny
    found = []        # ramki z tego przejścia, do zapisania w pamięci podręcznej
    finished = False  # czy doszliśmy do końca filmu (a nie np. break w pętli)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    desc = Path(video_path).name + (" (z pamięci)" if cached is not None else "")
    progress = tqdm(total=total, desc=desc, unit="kl", leave=False)

    frame_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:  # koniec filmu
                finished = True
                break
            if cached is not None:
                row = cached[frame_idx] if frame_idx < len(cached) else None
                bbox = None if row is None or row[0] < 0 else row.astype(int)
            else:
                faces = detector.get(frame_bgr)
                if faces:
                    best = max(faces, key=lambda f: f.det_score)
                    bbox = best.bbox.astype(int)  # [x1, y1, x2, y2]
                else:
                    bbox = None
                found.append(bbox)
            yield frame_idx, frame_bgr, bbox
            frame_idx += 1
            progress.update(1)
    finally:
        progress.close()
        cap.release()

    if use_cache and cached is None and finished:
        _save_cache(cache_file, found)


def crop_face(frame_bgr, bbox, size=256, margin=0.0, gray=True):
    """Wycina kwadrat z twarzą i skaluje go do size x size.

    Kwadrat ma środek w środku bbox i bok równy dłuższemu bokowi bbox,
    powiększony o margin (0.4 = o 40%). Przycina się do granic klatki.
    gray=True zwraca skalę szarości, gray=False kolor BGR.
    Zwraca None, gdy bbox jest None.
    """
    if bbox is None:
        return None

    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2  # środek twarzy
    side = int(max(x2 - x1, y2 - y1) * (1 + margin))  # bok kwadratu

    h, w = frame_bgr.shape[:2]
    left = max(cx - side // 2, 0)  # nie wychodzimy poza klatkę
    top = max(cy - side // 2, 0)
    right = min(left + side, w)
    bottom = min(top + side, h)

    crop = frame_bgr[top:bottom, left:right]  # najpierw wiersze potem kolumny
    if gray:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

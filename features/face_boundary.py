#Face Boundary

import cv2
import numpy as np
from insightface.app import FaceAnalysis

_detector = None


def get_detector():
    """Ładuje raz detektor twarzy i model 106 punktów twarzy z InsightFace na CPU"""
    global _detector
    if _detector is None:
        _detector = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "landmark_2d_106"],
            providers=["CPUExecutionProvider"],
        )
        _detector.prepare(ctx_id=-1, det_size=(320, 320))
    return _detector


def get_boundary_masks(landmarks, img_h, img_w):
    """Tworzy maski pasa wewnątrz i na zewnątrz konturu twarzy"""
    pts = landmarks.astype(np.int32)
    x, y, w, h = cv2.boundingRect(pts)

    szerokosc_pasa = max(5, int(w * 0.06))
    margines = szerokosc_pasa * 2

    crop_x1 = max(0, x - margines)
    crop_y1 = max(0, y - margines)
    crop_x2 = min(img_w, x + w + margines)
    crop_y2 = min(img_h, y + h + margines)

    crop_w = crop_x2 - crop_x1
    crop_h = crop_y2 - crop_y1
    if crop_w < 32 or crop_h < 32:
        return None

    pts_local = pts - np.array([crop_x1, crop_y1], dtype=np.int32)
    kontur = cv2.convexHull(pts_local)

    maska_twarzy = np.zeros((crop_h, crop_w), dtype=np.uint8)
    cv2.fillConvexPoly(maska_twarzy, kontur, 255)

    rozmiar = 2 * szerokosc_pasa + 1
    kernel = np.ones((rozmiar, rozmiar), dtype=np.uint8)
    mniejsza = cv2.erode(maska_twarzy, kernel)
    wieksza = cv2.dilate(maska_twarzy, kernel)

    pas_wewnatrz = (maska_twarzy > 0) & (mniejsza == 0)
    pas_zewnatrz = (wieksza > 0) & (maska_twarzy == 0)

    if not pas_wewnatrz.any() or not pas_zewnatrz.any():
        return None

    return (crop_x1, crop_y1, crop_x2, crop_y2), pas_wewnatrz, pas_zewnatrz


def licz(sciezka_filmu, step=5):
    """Główna funkcja metody: zwraca słownik cech granicy twarzy dla filmu."""
    detector = get_detector()
    cap = cv2.VideoCapture(str(sciezka_filmu))
    if not cap.isOpened():
        raise FileNotFoundError(f"Nie można otworzyć filmu: {sciezka_filmu}")

    noise_ratios = []
    sharp_ratios = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        #Analizujemy co piątą klatkę
        if frame_idx % step != 0:
            frame_idx += 1
            continue
        frame_idx += 1

        faces = detector.get(frame)
        if not faces:
            continue

        best_face = max(faces, key=lambda f: f.det_score)
        landmarks = best_face.landmark_2d_106
        if landmarks is None:
            continue

        img_h, img_w = frame.shape[:2]
        result = get_boundary_masks(landmarks, img_h, img_w)
        if result is None:
            continue

        (crop_x1, crop_y1, crop_x2, crop_y2), pas_wewnatrz, pas_zewnatrz = result
        crop_gray = cv2.cvtColor(frame[crop_y1:crop_y2, crop_x1:crop_x2], cv2.COLOR_BGR2GRAY)

        #różnica szumu
        odszumiony = cv2.medianBlur(crop_gray, 3)
        szum = np.abs(crop_gray.astype(np.float32) - odszumiony.astype(np.float32))
        szum_in = float(szum[pas_wewnatrz].mean())
        szum_out = float(szum[pas_zewnatrz].mean())
        if szum_out > 0.05:
            noise_ratios.append(szum_in / szum_out)

        #różnica ostrości
        ostrosc = np.abs(cv2.Laplacian(crop_gray, cv2.CV_32F))
        ostrosc_in = float(ostrosc[pas_wewnatrz].mean())
        ostrosc_out = float(ostrosc[pas_zewnatrz].mean())
        if ostrosc_out > 0.1:
            sharp_ratios.append(ostrosc_in / ostrosc_out)

    cap.release()

    return {
        "bnd_noise_ratio_median": float(np.median(noise_ratios)) if noise_ratios else None,
        "bnd_sharp_ratio_median": float(np.median(sharp_ratios)) if sharp_ratios else None,
    }


if __name__ == "__main__":
    print(licz("data/Alicja_1.mp4"))

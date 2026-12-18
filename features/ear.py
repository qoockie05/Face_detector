#Eye Aspect Ratio (wykrywanie mrugania)

import cv2
import numpy as np
from insightface.app import FaceAnalysis

#Numery punktów ze schematu 106 punktów twarzy InsightFace
LEFT_EYE = {
    "lewy_kacik": 35,
    "gora_lewo": 41,
    "gora_prawo": 42,
    "prawy_kacik": 39,
    "dol_prawo": 37,
    "dol_lewo": 36,
}
RIGHT_EYE = {
    "lewy_kacik": 89,
    "gora_lewo": 95,
    "gora_prawo": 96,
    "prawy_kacik": 93,
    "dol_prawo": 91,
    "dol_lewo": 90,
}
_detector = None

def get_detector():
    """Ładuje raz detektor twarzy i model 106 punktów twarzy z InsightFace na CPU."""
    global _detector
    if _detector is None:
        _detector = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "landmark_2d_106"],
            providers=["CPUExecutionProvider"],
        )
        _detector.prepare(ctx_id=-1, det_size=(320, 320))
    return _detector

def compute_eye_ear(landmarks, eye):
    """Liczy eae dla jednego oka"""
    pion_1 = np.linalg.norm(landmarks[eye["gora_lewo"]] - landmarks[eye["dol_lewo"]])
    pion_2 = np.linalg.norm(landmarks[eye["gora_prawo"]] - landmarks[eye["dol_prawo"]])
    poziom = np.linalg.norm(landmarks[eye["lewy_kacik"]] - landmarks[eye["prawy_kacik"]])

    if poziom < 1e-6:
        return None
    return float((pion_1 + pion_2) / (2.0 * poziom))


def count_blinks(ear_values, sample_fps):
    #Zlicza mrugnięcia
    if len(ear_values) < 5 or sample_fps <= 0:
        return 0, None

    prog = float(np.median(ear_values)) * 0.75
    czasy_mrugniec = []
    licznik_klatek = 0

    for val in ear_values:
        if val < prog:
            licznik_klatek += 1
        elif licznik_klatek > 0:
            czas_s = licznik_klatek / sample_fps
            if czas_s <= 1.0:
                czasy_mrugniec.append(czas_s)
            licznik_klatek = 0

    if not czasy_mrugniec:
        return 0, None
    return len(czasy_mrugniec), float(np.mean(czasy_mrugniec))


def licz(sciezka_filmu, step=2):
    """Główna funkcja metody: zwraca słownik cech EAR dla filmu"""
    detector = get_detector()
    cap = cv2.VideoCapture(str(sciezka_filmu))
    if not cap.isOpened():
        raise FileNotFoundError(f"Nie można otworzyć filmu: {sciezka_filmu}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_fps = fps / step

    ear_values = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        #analizujemy co drugą klatkę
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

        left_ear = compute_eye_ear(landmarks, LEFT_EYE)
        right_ear = compute_eye_ear(landmarks, RIGHT_EYE)
        if left_ear is not None and right_ear is not None:
            ear_values.append(0.5 * (left_ear + right_ear))

    cap.release()

    if not ear_values:
        return {
            "ear_mean": None,
            "ear_std": None,
            "ear_min": None,
            "ear_blinks_per_min": None,
            "ear_blink_duration_s": None,
        }

    czas_min = (len(ear_values) / sample_fps) / 60.0
    liczba_mrugniec, sredni_czas = count_blinks(ear_values, sample_fps)

    return {
        "ear_mean": float(np.mean(ear_values)),
        "ear_std": float(np.std(ear_values)),
        "ear_min": float(np.min(ear_values)),
        "ear_blinks_per_min": float(liczba_mrugniec / czas_min) if czas_min > 0 else None,
        "ear_blink_duration_s": sredni_czas,
    }


if __name__ == "__main__":
    print(licz("data/Alicja_1.mp4"))

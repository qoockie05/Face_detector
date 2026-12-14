#Compression Analysis

import cv2
import numpy as np
from insightface.app import FaceAnalysis

_detector = None


def get_detector():
    """Ładuje raz sam detektor twarzy z InsightFace na CPU"""
    global _detector
    if _detector is None:
        _detector = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection"],
            providers=["CPUExecutionProvider"],
        )
        _detector.prepare(ctx_id=-1, det_size=(320, 320))
    return _detector


def get_face_and_outer_box(bbox, img_h, img_w, margin=0.45):
    """Zwraca ramkę twarzy oraz powiększoną ramkę z jej otoczeniem"""
    face_x1 = max(0, int(bbox[0]))
    face_y1 = max(0, int(bbox[1]))
    face_x2 = min(img_w, int(bbox[2]))
    face_y2 = min(img_h, int(bbox[3]))

    face_w = face_x2 - face_x1
    face_h = face_y2 - face_y1

    outer_x1 = max(0, face_x1 - int(face_w * margin))
    outer_y1 = max(0, face_y1 - int(face_h * margin * 0.8))
    outer_x2 = min(img_w, face_x2 + int(face_w * margin))
    outer_y2 = min(img_h, face_y2 + int(face_h * margin * 1.1))

    face_box = (face_x1, face_y1, face_x2, face_y2)
    outer_box = (outer_x1, outer_y1, outer_x2, outer_y2)
    return face_box, outer_box


def compute_blockiness_8x8(gray, box, exclude_box=None):
    """Liczy blokowość 8x8 (skok jasności na granicach bloków / skok wewnątrz bloków)."""
    img_h, img_w = gray.shape

    #Wyrównujemy współrzędne do wielokrotności 8, żeby trafiać w siatkę bloków kodeka
    x1 = max(0, (box[0] // 8) * 8)
    y1 = max(0, (box[1] // 8) * 8)
    x2 = min(img_w, (box[2] // 8) * 8)
    y2 = min(img_h, (box[3] // 8) * 8)

    if x2 - x1 < 32 or y2 - y1 < 32:
        return None

    fragment = gray[y1:y2, x1:x2].astype(np.float32)

    #Maska pikseli branych pod uwagę (jeśli podano exclude_box, wycinamy środek twarzy)
    maska = np.ones(fragment.shape, dtype=bool)
    if exclude_box is not None:
        cut_x1 = max(0, exclude_box[0] - x1)
        cut_y1 = max(0, exclude_box[1] - y1)
        cut_x2 = max(0, exclude_box[2] - x1)
        cut_y2 = max(0, exclude_box[3] - y1)
        maska[cut_y1:cut_y2, cut_x1:cut_x2] = False

    diff_x = np.abs(np.diff(fragment, axis=1))
    diff_y = np.abs(np.diff(fragment, axis=0))

    #Bierzemy tylko pary pikseli, które oba leżą w masce
    diff_x_valid = maska[:, :-1] & maska[:, 1:]
    diff_y_valid = maska[:-1, :] & maska[1:, :]

    #Granice bloków wypadają co 8 pikseli (indeksy 7, 15, 23, ...)
    granica_x = np.zeros_like(diff_x, dtype=bool)
    granica_x[:, 7::8] = True

    granica_y = np.zeros_like(diff_y, dtype=bool)
    granica_y[7::8, :] = True

    skok_granica_x = diff_x[diff_x_valid & granica_x]
    skok_wnetrze_x = diff_x[diff_x_valid & ~granica_x]
    skok_granica_y = diff_y[diff_y_valid & granica_y]
    skok_wnetrze_y = diff_y[diff_y_valid & ~granica_y]

    if (
        len(skok_granica_x) == 0
        or len(skok_wnetrze_x) == 0
        or len(skok_granica_y) == 0
        or len(skok_wnetrze_y) == 0
    ):
        return None

    srednia_granica = 0.5 * (float(skok_granica_x.mean()) + float(skok_granica_y.mean()))
    srednie_wnetrze = 0.5 * (float(skok_wnetrze_x.mean()) + float(skok_wnetrze_y.mean()))

    if srednie_wnetrze < 1e-6:
        return None

    return srednia_granica / srednie_wnetrze


def licz(sciezka_filmu, step=5):
    """Główna funkcja metody: zwraca słownik cech analizy kompresji dla filmu."""
    detector = get_detector()
    cap = cv2.VideoCapture(str(sciezka_filmu))
    if not cap.isOpened():
        raise FileNotFoundError(f"Nie można otworzyć filmu: {sciezka_filmu}")

    ela_face_list = []
    ela_ratio_list = []
    block_ratio_list = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        #analizujemy co piątą klatkę
        if frame_idx % step != 0:
            frame_idx += 1
            continue
        frame_idx += 1

        faces = detector.get(frame)
        if not faces:
            continue

        best_face = max(faces, key=lambda f: f.det_score)
        img_h, img_w = frame.shape[:2]
        face_box, outer_box = get_face_and_outer_box(best_face.bbox, img_h, img_w)
        face_x1, face_y1, face_x2, face_y2 = face_box
        outer_x1, outer_y1, outer_x2, outer_y2 = outer_box

        #ela - Error Level Analysis
        ok_jpg, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok_jpg and face_x2 > face_x1 and face_y2 > face_y1:
            recomp = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            ela_map = np.abs(frame.astype(np.float32) - recomp.astype(np.float32)).mean(axis=2)

            #Wycinamy ela dla twarzy i dla pierścienia wokół niej
            ela_face = ela_map[face_y1:face_y2, face_x1:face_x2]
            ela_outer = ela_map[outer_y1:outer_y2, outer_x1:outer_x2]

            ring_mask = np.ones(ela_outer.shape, dtype=bool)
            ring_mask[
                face_y1 - outer_y1 : face_y2 - outer_y1,
                face_x1 - outer_x1 : face_x2 - outer_x1,
            ] = False

            if ring_mask.any():
                face_mean = float(ela_face.mean())
                ring_mean = float(ela_outer[ring_mask].mean())
                ela_face_list.append(face_mean)
                if ring_mean > 0.05:
                    ela_ratio_list.append(face_mean / ring_mean)

        #porownanie twarz vs pierścień wokół twarzy
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        block_face = compute_blockiness_8x8(gray, face_box)
        block_ring = compute_blockiness_8x8(gray, outer_box, exclude_box=face_box)

        if block_face is not None and block_ring is not None and block_ring > 1e-6:
            block_ratio_list.append(block_face / block_ring)

    cap.release()

    return {
        "comp_ela_face_mean": float(np.mean(ela_face_list)) if ela_face_list else None,
        "comp_ela_ratio_median": float(np.median(ela_ratio_list)) if ela_ratio_list else None,
        "comp_block_ratio_mean": float(np.mean(block_ratio_list)) if block_ratio_list else None,
    }
if __name__ == "__main__":
    wynik = licz("data/Alicja_1.mp4")
    print(wynik)

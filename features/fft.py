# metoda FFT mierzy ile energii twarzy leży w wysokich częstotliwościach
# (drobne detale: pory, rzęsy, szum)
# deepfake jest generowany w niskiej rozdzielczości i powiększany więc twarz wychodzi gładsza i am mniej energii

import numpy as np
from features.face_frames import iter_frames, crop_face

# data/ - oryginały - deepfake ma 3-8x mniej detali. nie wiadomo czy przez deepfake czy kompresje
# data/wyrownane/ - czy roznica nie wynika z innych ustawien? dane sie nie zmienily
# data/scisniete/ - prawdziwe filmy scisnieto do ok 2 Mb/s - gorzej niz deepfake'i
# jesli FFT miałoby mierzyć kompresje to te gorzej zapisane filmy powinny spaść do poziomu deepfake'ów ale mimo stracenia detali, wciąz maja wiecej
# => roznica w FFT nie bierze sie z kompresji
# deepfake faktycznie ma gładszą twarz, bo generator tworzy w niskiej rozdzielczości i rozmywa 

def high_freq_ratio(gray_face, cutoff=0.5):
    """Udział wysokich częstotliwości w widmie obrazu"""
    img = gray_face.astype(np.float32)
    img -= img.mean()#usuwamy średnią jasność

    h, w = img.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    img *= window # wygaszamy brzegi obrazu

    spectrum = np.fft.fftshift(np.fft.fft2(img)) # FFT, niskie częstotliwości na środek
    power = np.abs(spectrum) ** 2 # energia każdej częstotliwości

    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2) # odległość od środka

    return float(power[r > cutoff].sum() / power.sum())

def background_bbox(bbox,frame_width):
    """Ramka na tło: taka jak twarz"""
    x1, y1, x2, y2 = bbox
    shift = int(max(x2 - x1, y2 - y1) * 1.5)
    if x1 > frame_width - x2:
        shift = -shift
    return np.array([x1 + shift, y1, x2 + shift, y2])

def licz(sciezka_filmu):
    """Cechy FFT dla całego filmu (średnia i odchylenie po klatkach)"""
    face_vals, ratio_vals = [], []
    for idx, frame, bbox in iter_frames(sciezka_filmu):
        if bbox is None:
            continue
        face = high_freq_ratio(crop_face(frame, bbox))
        bg = high_freq_ratio(crop_face(frame, background_bbox(bbox, frame.shape[1])))
        face_vals.append(face)
        if bg > 0:
            ratio_vals.append(face / bg)

    if not face_vals:
        return {"fft_hf_face_mean": None, "fft_hf_face_std": None,
                "fft_hf_ratio_mean": None, "fft_hf_ratio_std": None}

    return {
        "fft_hf_face_mean": float(np.mean(face_vals)),
        "fft_hf_face_std": float(np.std(face_vals)),
        "fft_hf_ratio_mean": float(np.mean(ratio_vals)) if ratio_vals else None,
        "fft_hf_ratio_std": float(np.std(ratio_vals)) if ratio_vals else None,
    }

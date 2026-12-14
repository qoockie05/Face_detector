# metoda LBP: opisuje mikroteksture skóry - porównuje piksel z 8 sąsiadami
# z histogramu wzroców liczy entropię, udział wzorców regularnyhc i zmienność tekstury między klatkami
# deepfake ma gładszą skórę - mniej szumu i niższą entropię

import numpy as np
from skimage.feature import local_binary_pattern
from features.face_frames import iter_frames, crop_face

# entropia i udział uniform idealnie rozdzielają real od ai
# po wyrównaniu ustawien wynik sie nie zmienia
# po mocnym ścięciu prawdziwe filmy robią się gładsze => czesc roznicy to kompresja, ale reszta to prawdziwa gładkość deepfake'a
# zmienność w czasie - deepfake o dziwo jest stabilniejsze


P = 8 # sąsiedzi
R = 1 # promień
N_BINS = P + 2


def lbp_histogram(gray_face):
    """Histogram LBP twarzy: jaki procent pikseli ma każdy z 10 wzorców"""
    codes = local_binary_pattern(gray_face, P, R, method="uniform")
    hist, _ = np.histogram(codes, bins=N_BINS, range=(0, N_BINS))
    return hist / hist.sum()  # procenty zamiast liczby pikseli


def entropy(hist):
    """Entropia histogramu: jak równo rozłożone są wzorce" (0 = jeden wzorzec, ok. 3.32 = wszystkie po równo)"""
    p = hist[hist > 0]  #puste grupy pomijamy
    return float(-(p * np.log2(p)).sum())


def uniform_share(hist):
    """Udział pikseli z regularnym wzorcem, bez nieregularnego szumu"""
    return float(1.0 - hist[P + 1])

def chi2_distance(h1, h2):
    """Odległość ch^2 między dwoma histogramami"""
    return float(0.5 * np.sum((h1 - h2) ** 2 / (h1 + h2 + 1e-10)))


def licz(sciezka_filmu):
    """Cechy LBP dla całego filmu: średnie po klatkach i zmienność tekstury w czasie"""
    entropies, uniforms, changes = [], [], []
    prev_hist = None
    for idx, frame, bbox in iter_frames(sciezka_filmu):
        if bbox is None:
            prev_hist = None# przerwa w twarzy
            continue
        hist = lbp_histogram(crop_face(frame, bbox))
        entropies.append(entropy(hist))
        uniforms.append(uniform_share(hist))
        if prev_hist is not None:
            changes.append(chi2_distance(prev_hist, hist))
        prev_hist = hist

    if not entropies:
        return {"lbp_entropy_mean": None, "lbp_uniform_mean": None,
                "lbp_entropy_std": None, "lbp_change_mean": None}

    return {
        "lbp_entropy_mean": float(np.mean(entropies)),
        "lbp_uniform_mean": float(np.mean(uniforms)),
        "lbp_entropy_std": float(np.std(entropies)),
        "lbp_change_mean": float(np.mean(changes)) if changes else None,
    }
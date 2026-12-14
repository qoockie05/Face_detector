# metoda DCT: analizuje współczynniki w blokach
# sprawdza prawo Benforda dla pierwszych cyfr współczynników i udział zer, bo podwójna kompresja i wklejona twarz zaburzają naturalny rozkład

import numpy as np
from scipy.fft import dctn
from features.face_frames import iter_frames, crop_face
from features.fft import background_bbox

# Rozkład Benforda: jak często dana cyfra (1–9) jest pierwszą cyfrą liczby
BENFORD = np.log10(1 + 1 / np.arange(1, 10))

#dzielimy na małe kafelki i sprawdzamy czy wzorki układają się jak na naturalnych zdjęciach i ile kafelków jest prawie pustych - bez szczegółów
# twarze z deepfake'ów odstają od prawdziwych - są gładszem mniej "pustych" kafelków
# prawdziwe nagrania zapisano w gorszej jakości, ale nadal wyglądały "naturalniej" niż podróbki
# nie działa porównanie twarzy z tłem - miało uodpornić metodę na róznice w nagraniach, ale wprowadza w błąd
def block_dct(gray, block=8):
    """DCT każdego kafelka 8x8"""
    img = gray.astype(np.float32) - 128 # wartości wokół zera
    h, w = img.shape
    img = img[: h - h % block, : w - w % block] # musi dzielić przez 8
    n_r, n_c = img.shape[0] // block, img.shape[1] // block
    blocks = img.reshape(n_r, block, n_c, block).swapaxes(1, 2)
    coefs = dctn(blocks, axes=(2, 3), norm="ortho")# DCT wszystkich kafelków naraz
    return coefs.reshape(-1, block * block)


def benford_distance(coefs):
    """Jak bardzo pierwsze cyfry współczynników odbiegają od prawa Benforda"""
    ac = np.abs(coefs[:, 1:]).ravel()# pomijamy kolumnę 0 
    ac = ac[ac >= 1]#bardzo małe wartości to szum, nie mają sensownej pierwszej cyfry
    if ac.size == 0:
        return None
    first = (ac / 10 ** np.floor(np.log10(ac))).astype(int)
    hist = np.bincount(first, minlength=10)[1:10] / ac.size
    return float(0.5 * np.abs(hist - BENFORD).sum())


def zero_fraction(coefs, thr=1.0):
    """Udział współczynników AC bliskich zeru - kafelków bez drobnych szczegółów"""
    return float((np.abs(coefs[:, 1:]) < thr).mean())


def frame_features(gray):
    """Benford i udział zer dla jednego obrazka w skali szarości."""
    coefs = block_dct(gray)
    return benford_distance(coefs), zero_fraction(coefs)

def mean_std(values):
    """Średnia i odchylenie listy liczb"""
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values))

def licz(sciezka_filmu):
    """Cechy DCT dla całego filmu: twarz oraz różnica- twarz minus tło."""
    benf_face, zero_face, benf_diff, zero_diff = [], [], [], []

    for idx, frame, bbox in iter_frames(sciezka_filmu):
        if bbox is None:
            continue
        b_face, z_face = frame_features(crop_face(frame, bbox))
        b_bg, z_bg = frame_features(crop_face(frame, background_bbox(bbox, frame.shape[1])))

        zero_face.append(z_face)
        zero_diff.append(z_face - z_bg)
        if b_face is not None:
            benf_face.append(b_face)
            if b_bg is not None:
                benf_diff.append(b_face - b_bg)

    result = {}
    for name, values in [("benford_face", benf_face), ("zero_face", zero_face),
                         ("benford_diff", benf_diff), ("zero_diff", zero_diff)]:
        mean, std = mean_std(values)
        result[f"dct_{name}_mean"] = mean
        result[f"dct_{name}_std"] = std
    return result
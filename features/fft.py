import numpy as np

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
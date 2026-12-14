from pathlib import Path
from time import perf_counter
import cv2
import dlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Informacje
# Celem metody jest sprawdzenie, czy ruch twarzy na nagraniu jest naturalny.
# Porównujemy kolejne klatki filmu i sprawdzamy, jak przemieszczają się piksele.
# Ograniczamy wpływ ruchu całej głowy, aby skupić się na ruchu samej twarzy.
# Sprawdzamy, czy poszczególne obszary twarzy poruszają się w spójny sposób.
# Twarz wygenerowana przez AI może poruszać się zbyt płynnie,
# gwałtownie zmieniać kształt lub wykazywać nienaturalne deformacje.
# Metoda wykorzystuje algorytm Farnebacka do analizy ruchu.
# Zwraca 25 cech liczbowych, które pomogą odróżnić nagranie
# rzeczywiste od wygenerowanego przez AI.

# Wnioski
# Udało się obliczyć wszystkie 25 cech dla 12 nagrań.
# Średni udział poprawnych pomiarów wyniósł 94,28%.
# Ograniczono wpływ ruchu całej głowy na analizę ruchu twarzy.
# Nagrania AI wykazywały średnio mniejszą intensywność ruchu
# oraz mniejsze różnice w ruchu poszczególnych obszarów twarzy.
# W 23 z 24 cech opisujących ruch uzyskano niższe średnie wartości dla AI.
# Wyniki wskazują, że metoda może pomóc w wykrywaniu nagrań AI.

ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == 'features' else Path(__file__).resolve().parent
RESULTS_DIR = ROOT / 'results_optical_flow'
MODEL_PATH = ROOT / 'models' / 'shape_predictor_68_face_landmarks.dat'
DETECTION_MAX_SIZE, TRACKING_MIN_QUALITY, MAX_TRACKING_FRAMES = 640, 7.0, 15
SIZE, TARGET_FPS = 160, 25.0
ANCHORS = np.array([27, 28, 29, 30, 36, 39, 42, 45])
METRICS = ('global_magnitude', 'residual_mean', 'residual_p95', 'coherence',
           'divergence', 'curl', 'regional_difference', 'residual_acceleration')

def scale_rect(rect, src, dst):
    #przelicza wspolprzedne prostokata otaczajacego twarz
    sy, sx = dst[0] / src[0], dst[1] / src[1]
    l, t = max(0, round(rect.left() * sx)), max(0, round(rect.top() * sy))
    r, b = min(dst[1] - 1, round(rect.right() * sx)), min(dst[0] - 1, round(rect.bottom() * sy))
    return dlib.rectangle(l, t, r, b) if r > l and b > t else None


class FaceTracker:
    def __init__(self, detector):
        self.detector, self.tracker, self.age = detector, None, 0

    def get_face(self, gray):
        #wykrywa twarz
        scale = min(1.0, DETECTION_MAX_SIZE / max(gray.shape))
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
        for img, up in [(small, 0), (small, 1)] + ([(gray, 0)] if scale < 1 else []):
            faces = self.detector(img, up)
            if faces:
                face = scale_rect(max(faces, key=lambda r: r.width() * r.height()), img.shape, gray.shape)
                if face is not None:
                    rect = scale_rect(face, gray.shape, small.shape)
                    self.tracker = dlib.correlation_tracker() if rect else None
                    if self.tracker:
                        self.tracker.start_track(small, dlib.drectangle(rect))
                    self.age = 0
                    return face, 'detected'
        if self.tracker and self.age < MAX_TRACKING_FRAMES:
            q = self.tracker.update(small)
            if np.isfinite(q) and q >= TRACKING_MIN_QUALITY:
                face = scale_rect(self.tracker.get_position(), small.shape, gray.shape)
                if face:
                    self.age += 1
                    return face, 'tracked'
        self.tracker = None
        return None, 'missing'


def prepare_face(gray, points):
    #normalizuje obraz twarzy do 160x160
    left, right = points[36:42].mean(0), points[42:48].mean(0)
    axis = right - left
    distance = np.linalg.norm(axis)
    if distance < 8:
        return None
    center = (left + right) / 2
    angle = np.degrees(np.arctan2(axis[1], axis[0]))
    matrix = cv2.getRotationMatrix2D(tuple(center), angle, 55 / distance)
    matrix[:, 2] += np.array([80, 55]) - center
    image = cv2.warpAffine(gray, matrix, (SIZE, SIZE))
    support = cv2.warpAffine(np.ones_like(gray), matrix, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    landmarks = cv2.transform(points[None].astype(np.float32), matrix)[0]
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(landmarks).astype(np.int32)), 1)
    mask = cv2.erode(mask & support, np.ones((9, 9), np.uint8))
    return image, landmarks, mask


def measure_flow(previous, current, dt):
    #onlicza przepływ optyczny pomiędza dwiema kliatkami. wyznacza 7 parametrów opisujących wielkość i lokalne deformacje ruchu
    old, p, old_mask = previous
    new, q, new_mask = current
    matrix, inliers = cv2.estimateAffinePartial2D(q[ANCHORS], p[ANCHORS], method=cv2.LMEDS)
    if matrix is None or not np.isfinite(matrix).all() or inliers is None or inliers.sum() < 4:
        return None, "affine_failed", np.nan, np.nan
    warped = cv2.warpAffine(new, matrix, (SIZE, SIZE))
    mask = old_mask & cv2.warpAffine(new_mask, matrix, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8)).astype(bool)
    area = int(mask.sum())
    if area < 500:
        return None, "small_mask", area, np.nan
    raw_mask = cv2.erode(old_mask & new_mask, np.ones((7, 7), np.uint8)).astype(bool)
    if raw_mask.sum() < 500:
        return None, "small_raw_mask", area, np.nan
    aligned = cv2.transform(q[ANCHORS][None].astype(np.float32), matrix)[0]
    alignment_error = float(np.sqrt(np.mean(np.sum((aligned - p[ANCHORS]) ** 2, axis=1))))
    raw = cv2.calcOpticalFlowFarneback(old, new, None, .5, 3, 15, 3, 5, 1.2, 0) / dt
    flow = cv2.calcOpticalFlowFarneback(old, warped, None, .5, 3, 15, 3, 5, 1.2, 0) / dt
    magnitude = np.linalg.norm(flow, axis=2)
    u, v = flow[:, :, 0], flow[:, :, 1]
    du_y, du_x = np.gradient(u)
    dv_y, dv_x = np.gradient(v)
    mean = float(magnitude[mask].mean())
    coherence = float(np.linalg.norm(flow[mask].mean(axis=0)) / max(mean, 1e-8))
    regions = [magnitude[a:b, c:d][mask[a:b, c:d]] for a,b in [(0,80),(80,160)] for c,d in [(0,80),(80,160)]]
    region_means = [r.mean() for r in regions if len(r) >= 100]
    return dict(global_magnitude=float(np.linalg.norm(raw, axis=2)[raw_mask].mean()),
                residual_mean=mean, residual_p95=float(np.percentile(magnitude[mask], 95)),
                coherence=coherence, divergence=float(np.abs(du_x + dv_y)[mask].mean()),
                curl=float(np.abs(dv_x - du_y)[mask].mean()),
                regional_difference=float(np.std(region_means)) if len(region_means) >= 2 else np.nan), "accepted", area, alignment_error


def analyze_video(video_path):
    #analizuje film, normalizuje twarz, oblicza przyspieszenie ruchu
    tracker = FaceTracker(dlib.get_frontal_face_detector())
    predictor = dlib.shape_predictor(str(MODEL_PATH))
    cap = cv2.VideoCapture(str(video_path))
    rows, previous, previous_speed, previous_time = [], None, None, None
    previous_midpoint = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError('Cannot read video or FPS')
        index, sample_index = 0, 0
        sample_fps = min(fps, TARGET_FPS)
        max_gap = np.ceil(fps / sample_fps - 1e-9) / fps + 1e-8
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            time = index / fps
            index += 1
            if index - 1 < round(sample_index * fps / sample_fps):
                continue
            sample_index += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face, source = tracker.get_face(gray)
            row = dict(klatka=index-1, czas_s=time, detection_source=source,
                       status='missing_face', pair_dt=np.nan, mask_pixels=np.nan, alignment_error=np.nan, **dict.fromkeys(METRICS, np.nan))
            current, speed, midpoint = None, None, None
            if face is not None:
                lm = predictor(gray, face)
                points = np.array([(lm.part(i).x, lm.part(i).y) for i in range(68)], dtype=float)
                current = prepare_face(gray, points)
                row['status'] = 'normalization_failed' if current is None else 'no_previous'
                if current is not None and previous is not None:
                    dt = time - previous_time
                    row['pair_dt'] = dt
                    row['status'] = 'time_gap'
                    if 0 < dt <= max_gap:
                        values, status, area, error = measure_flow(previous, current, dt)
                        row.update(status=status, mask_pixels=area, alignment_error=error)
                        if values is not None:
                            row.update(values)
                            speed = values['residual_mean']
                            midpoint = (time + previous_time) / 2
                            if previous_speed is not None and previous_midpoint is not None:
                                row['residual_acceleration'] = abs(speed - previous_speed) / (midpoint - previous_midpoint)
            rows.append(row)
            previous, previous_speed, previous_time = current, speed, time
            previous_midpoint = midpoint
    finally:
        cap.release()
    if not rows:
        raise ValueError('No decoded frames')
    return pd.DataFrame(rows)


def calculate_features(df):
    #oblicza średnią, odchylenie standardowe i 95. percentyl dla każdego z ośmiu parametrów ruchu
    features = {'optical_flow_valid_rate': float(df.status.eq('accepted').sum() / max(len(df)-1, 1))}
    for metric in METRICS:
        values = df[metric].dropna().to_numpy()
        for name, function in [('mean', np.mean), ('std', np.std), ('p95', lambda x: np.percentile(x, 95))]:
            features[f'optical_flow_{metric}_{name}'] = float(function(values)) if len(values) else None
    return features


def licz(sciezka_filmu: str) -> dict:
    #uruchamia analize 1 filmu i zwraca slownik 25 cech
    return calculate_features(analyze_video(sciezka_filmu))


def save_plot(df, name):
    #generuje i zapisuje osiem wykresow
    folder = RESULTS_DIR / 'wykresy' / 'optical_flow'
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 2, figsize=(13, 10), sharex=True)
    for ax, metric in zip(axes.flat, METRICS):
        ax.plot(df.czas_s, df[metric])
        ax.set_title(metric)
        ax.grid(alpha=.3)
    fig.supxlabel('Time [s]')
    fig.tight_layout()
    fig.savefig(folder / f'{name}.png', dpi=150)
    plt.close(fig)


def data_directory():
    #ściezka do pliku
    cfg = ROOT / 'config.local.yaml'
    if cfg.exists():
        import yaml
        path = Path(yaml.safe_load(cfg.read_text(encoding='utf-8'))['dane']).expanduser()
        return path if path.is_absolute() else ROOT / path
    return ROOT / 'data'


def main():
    folder = RESULTS_DIR / 'klatki' / 'optical_flow'
    folder.mkdir(parents=True, exist_ok=True)
    videos = sorted(data_directory().glob('*.mp4'))
    results, diagnostics = [], []
    for i, video in enumerate(videos, 1):
        start = perf_counter()
        print(f'[{i}/{len(videos)}] {video.name}')
        try:
            df = analyze_video(video)
            features = calculate_features(df)
            df.to_csv(folder / f'{video.stem}.csv', index=False, encoding='utf-8')
            save_plot(df, video.stem)
            results.append(dict(plik=video.name, osoba=video.stem.split('_')[0].lower(),
                                typ='ai' if '_ai_' in video.stem.lower() else 'real', **features))
            counts = df.status.value_counts()
            diagnostics.append(dict(plik=video.name, sampled_frames=len(df),
                                    valid_rate=features['optical_flow_valid_rate'],
                                    processing_time_s=perf_counter()-start,
                                    mean_pair_dt=df.pair_dt.mean(),
                                    mean_mask_pixels=df.mask_pixels.mean(),
                                    mean_alignment_error=df.alignment_error.mean(),
                                    **{s: int(counts.get(s, 0)) for s in ('accepted','missing_face','normalization_failed','no_previous','time_gap','affine_failed','small_mask','small_raw_mask')}))
        except Exception as error:
            print(f'  Error: {error}')
    if results:
        pd.DataFrame(results).to_csv(RESULTS_DIR / 'features_optical_flow.csv', index=False, encoding='utf-8')
        pd.DataFrame(diagnostics).to_csv(RESULTS_DIR / 'processing_optical_flow.csv', index=False, encoding='utf-8')
    print(f'Analyzed videos: {len(results)}/{len(videos)}')


if __name__ == '__main__':
    main()

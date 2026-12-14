from pathlib import Path
from time import perf_counter
import cv2
import dlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Informacje
# Celem metody jest sprawdzenie, czy twarz zachowuje naturalny kształt podczas ruchu.
# Wyznaczamy 68 punktów charakterystycznych twarzy, np. na oczach, nosie i ustach.
# Sprawdzamy, jak zmieniają się odległości między tymi punktami w kolejnych klatkach.
# Badamy, czy nos, usta, oczy i szczęka zachowują naturalne proporcje.
# Ograniczamy wpływ położenia, wielkości i obrotu głowy na wyniki pomiarów.
# Analizujemy głównie klatki, w których twarz jest skierowana w stronę kamery.
# Twarz wygenerowana przez AI może nienaturalnie zmieniać swoje proporcje,
# drgać, deformować się lub być nadmiernie stabilna.
# Zwracamy 29 cech liczbowych, które pomogą odróżnić nagranie
# rzeczywiste od wygenerowanego przez AI.

# Wnioski
# Udało się obliczyć wszystkie 29 cech dla 12 nagrań.
# Średni udział klatek wykorzystanych do analizy wyniósł 44,65%.
# Normalizacja ograniczyła wpływ położenia, wielkości i obrotu twarzy.
# Nagrania AI wykazywały średnio mniejsze zmiany proporcji twarzy.
# Zaobserwowano mniejszą zmienność odległości między oczami,
# szerokości nosa, szerokości ust oraz wysokości twarzy.
# W 19 z 28 cech opisujących geometrię i ruch punktów
# uzyskano niższe średnie wartości dla nagrań AI.
# Duże obroty głowy ograniczają liczbę poprawnych pomiarów.


ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == 'features' else Path(__file__).resolve().parent
RESULTS_DIR = ROOT / 'results_landmarks'
MODEL_PATH = ROOT / 'models' / 'shape_predictor_68_face_landmarks.dat'

DETECTION_MAX_SIZE, TRACKING_MIN_QUALITY, MAX_TRACKING_FRAMES = 640, 7.0, 15
MAX_YAW, MAX_PITCH, MAX_REPROJECTION_ERROR = 25.0, 25.0, 0.08
MIN_SEGMENT_FRAMES, EDGE_TRIM_FRAMES, TARGET_FPS = 6, 1, 25.0

GEOMETRY = ['eye_distance', 'nose_width', 'nose_length', 'mouth_width','mouth_height', 'jaw_width', 'face_height', 'symmetry']
POSE_THRESHOLDS = (20, 25, 30)
STABLE_POINTS = np.array([27, 28, 29, 30, 31, 33, 35, 36, 39, 42, 45])
ANCHORS = np.array([27, 28, 29, 30, 36, 39, 42, 45])
POSE_INDICES = [30, 8, 36, 45, 48, 54]
MODEL_POINTS = np.array([(0, 0, 0), (0, 330, 65), (-225, -170, 135),
                         (225, -170, 135), (-150, 150, 125), (150, 150, 125)], dtype=np.float64)


def scale_rect(rect, src, dst):
    #przelicza współrzędne prostokąta otaczajacego twarz o roznych rozdzielczosciach
    sy, sx = dst[0] / src[0], dst[1] / src[1]
    l, t = max(0, round(rect.left() * sx)), max(0, round(rect.top() * sy))
    r, b = min(dst[1] - 1, round(rect.right() * sx)), min(dst[0] - 1, round(rect.bottom() * sy))
    return dlib.rectangle(l, t, r, b) if r > l and b > t else None


class FaceTracker:
    def __init__(self, detector):
        #inicjalizacja detekoru twarz
        self.detector, self.tracker, self.age = detector, None, 0

    def get_face(self, gray):
        #wykrywa twarz w obrazie szarosci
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


def estimate_pose(points, shape, face, previous):
    #oblicza orientacje glowy na podstawie 6 punktów
    h, w = shape
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=float)
    dist, img_pts = np.zeros((4, 1)), points[POSE_INDICES].astype(np.float64)
    guesses = [{}] + ([dict(rvec=previous[0].copy(), tvec=previous[1].copy(), useExtrinsicGuess=True)] if previous else [])
    best = None
    for guess in guesses:
        try:
            ok, r, t = cv2.solvePnP(MODEL_POINTS, img_pts, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE, **guess)
            if not (ok and np.isfinite(r).all() and np.isfinite(t).all()):
                continue
            rot = cv2.Rodrigues(r)[0]
            if np.any((rot @ MODEL_POINTS.T + t.reshape(3, 1))[2] <= 0):
                continue
            proj = cv2.projectPoints(MODEL_POINTS, r, t, cam, dist)[0].reshape(-1, 2)
            err = float(np.sqrt(np.mean(np.sum((img_pts - proj) ** 2, axis=1))) / np.hypot(face.width(), face.height()))
            angles = np.array(cv2.RQDecomp3x3(rot)[0])
            if np.isfinite(err) and np.isfinite(angles).all() and (best is None or err < best[0]):
                best = (err, angles, r, t)
        except cv2.error:
            pass
    return best


def normalize(points):
    #normalizacja wspolrzednych twarzy
    centered = points - points[ANCHORS].mean(axis=0)
    scale = np.sqrt(np.mean(np.sum(centered[ANCHORS] ** 2, axis=1)))
    eye_axis = points[42:48].mean(axis=0) - points[36:42].mean(axis=0)
    if not np.isfinite(scale) or scale <= 1e-8 or np.linalg.norm(eye_axis) <= 1e-8:
        return None
    angle = np.arctan2(eye_axis[1], eye_axis[0])
    c, s = np.cos(angle), np.sin(angle)
    return centered @ np.array([[c, -s], [s, c]]) / scale


def align(points, reference):
    #dopasowanie wspolrzednych punktow twarzy do punktow referencyjnych
    u, _, vt = np.linalg.svd(points[ANCHORS].T @ reference[ANCHORS])
    corr = np.eye(2)
    corr[-1, -1] = np.linalg.det(u @ vt)
    return points @ u @ corr @ vt


def geometry(points):
    #oblicza 8 parametrow twarzy: odległość między oczami, szerokość i długość nosa, szerokość i wysokość ust, szerokość szczęki, wysokość twarzy oraz asymetrię
    d = lambda a, b: float(np.linalg.norm(points[a] - points[b]))
    eyes = float(np.linalg.norm(points[36:42].mean(axis=0) - points[42:48].mean(axis=0)))
    pairs = [(0, 16), (2, 14), (4, 12), (6, 10), (31, 35), (36, 45), (39, 42), (48, 54)]
    asym = float(np.mean([abs(d(a, 30) - d(b, 30)) for a, b in pairs]))
    vals = [eyes, d(31, 35), d(27, 33), d(48, 54), d(51, 57), d(4, 12), d(27, 8), asym]
    return dict(zip(GEOMETRY, vals))


def analyze_video(video_path):
    #Analizuje film klatka po klatce, wykrywa twarz, wyznacza 68 punktów charakterystycznych, sprawdza orientację głowy i oblicza geometrię zaakceptowanych klatek. Zwraca tabelę pomiarów oraz listę znormalizowanych punktów twarzy
    tracker = FaceTracker(dlib.get_frontal_face_detector())
    predictor = dlib.shape_predictor(str(MODEL_PATH))
    cap = cv2.VideoCapture(str(video_path))
    rows, shapes, previous = [], [], None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f'Cannot read video or FPS: {video_path}')
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face, source = tracker.get_face(gray)
            row = dict(klatka=len(rows), czas_s=len(rows) / fps, detection_source=source,
                       pitch=np.nan, yaw=np.nan, reprojection_error=np.nan, valid_geometry=False, rejection_reason='missing_face',
                       **dict.fromkeys(GEOMETRY, np.nan))
            norm, pose = None, None
            if face is not None:
                row['rejection_reason'] = 'pose_failed'
                lm = predictor(gray, face)
                pts = np.array([(lm.part(i).x, lm.part(i).y) for i in range(68)], dtype=float)
                pose = estimate_pose(pts, gray.shape, face, previous)
                if pose is not None:
                    err, (pitch, yaw, _), r, t = pose
                    row.update(pitch=pitch, yaw=yaw, reprojection_error=err)
                    if err > MAX_REPROJECTION_ERROR:
                        row['rejection_reason'] = 'reprojection'
                    elif abs(yaw) > MAX_YAW or abs(pitch) > MAX_PITCH:
                        row['rejection_reason'] = 'pose_limit'
                    else:
                        row['rejection_reason'] = 'normalization'
                        norm = normalize(pts)
                        if norm is not None:
                            row.update(geometry(norm), valid_geometry=True, rejection_reason='accepted')
            previous = (pose[2], pose[3]) if pose and pose[0] <= MAX_REPROJECTION_ERROR else None
            rows.append(row)
            shapes.append(norm)
    finally:
        cap.release()
    if not rows:
        raise ValueError(f'No decoded frames: {video_path}')
    return pd.DataFrame(rows), shapes


def valid_segments(mask):
    #odrzuca segmenty krotsze niz 6 klatek i usuwa pierwsza i ostatnia klatke kazdego segmentu
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    segs = [s[EDGE_TRIM_FRAMES:-EDGE_TRIM_FRAMES or None] for s in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(s) >= MIN_SEGMENT_FRAMES]
    return [s for s in segs if len(s) >= 3]


def resample(times, values):
    #porownanie nagran o roznej czestotliwosciach klatek
    grid = np.arange(times[0], times[-1] + 1e-9, 1 / TARGET_FPS)
    return np.column_stack([np.interp(grid, times, col) for col in values.T])


def calculate_features(df, shapes):
    #oblicza 29 cech liczbowych opisujących stabilność i dynamikę geometrii twarzy w całym nagraniu
    segments = valid_segments(df.valid_geometry.to_numpy(dtype=bool))
    features = {'facial_landmarks_valid_rate': float(sum(map(len, segments)) / len(df)) if len(df) else 0.0}
    features.update({f'facial_landmarks_{n}_{m}': None for n in GEOMETRY for m in ('std', 'iqr', 'velocity')})
    features.update(facial_landmarks_jitter_mean=None, facial_landmarks_jitter_p95=None,
                    facial_landmarks_stable_jitter_mean=None, facial_landmarks_stable_jitter_p95=None)

    times = df.czas_s.to_numpy()
    jitter, stable_jitter, geom_samples, velocities = [], [], [], []
    for seg in segments:
        vals = resample(times[seg], df.loc[seg, GEOMETRY].to_numpy(dtype=float))
        if len(vals) < 2:
            continue
        geom_samples.append(vals)
        velocities.append(np.abs(np.diff(vals, axis=0)) * TARGET_FPS)
        aligned = resample(times[seg], np.array([align(shapes[i], shapes[seg[0]]).ravel() for i in seg])).reshape(-1, 68, 2)
        displacement = np.sum(np.diff(aligned, axis=0) ** 2, axis=2)
        jitter.extend(np.sqrt(displacement.mean(axis=1)) * TARGET_FPS)
        stable_jitter.extend(np.sqrt(displacement[:, STABLE_POINTS].mean(axis=1)) * TARGET_FPS)

    if geom_samples:
        vals, speed = np.concatenate(geom_samples), np.concatenate(velocities)
        for i, name in enumerate(GEOMETRY):
            col = vals[:, i]
            for m, v in [('std', np.std(col)), ('iqr', np.percentile(col, 75) - np.percentile(col, 25)), ('velocity', np.mean(speed[:, i]))]:
                features[f'facial_landmarks_{name}_{m}'] = float(v)
    if jitter:
        features['facial_landmarks_jitter_mean'] = float(np.mean(jitter))
        features['facial_landmarks_jitter_p95'] = float(np.percentile(jitter, 95))
    if stable_jitter:
        features['facial_landmarks_stable_jitter_mean'] = float(np.mean(stable_jitter))
        features['facial_landmarks_stable_jitter_p95'] = float(np.percentile(stable_jitter, 95))
    return features


def quality_diagnostics(df):
    #oblicza statystyki jakosci analizy i zlicza przyczyny odrzucenia klatek
    n = len(df)
    if n == 0:
        raise ValueError('Cannot calculate diagnostics for an empty video.')
    used = sum(map(len, valid_segments(df.valid_geometry.to_numpy(dtype=bool))))
    counts = df.rejection_reason.value_counts()
    result = dict(valid_frames=int(df.valid_geometry.sum()), used_frames=used,
                  raw_valid_rate=float(df.valid_geometry.mean()), valid_rate=used / n)
    for reason in ('missing_face', 'pose_failed', 'reprojection', 'pose_limit', 'normalization'):
        result[f'rejected_{reason}'] = int(counts.get(reason, 0))
    result['rejected_segment'] = result['valid_frames'] - used
    # Pose-gate rates measure pose eligibility, not normalization success.
    quality = df.reprojection_error.le(MAX_REPROJECTION_ERROR)
    for limit in POSE_THRESHOLDS:
        mask = quality & df.yaw.abs().le(limit) & df.pitch.abs().le(limit)
        result[f'pose_gate_rate_{limit}'] = float(mask.mean())
        result[f'pose_gate_segment_rate_{limit}'] = sum(map(len, valid_segments(mask.to_numpy()))) / n
    return result


def licz(sciezka_filmu: str) -> dict:
    #analza pojedynczego filmu i zwrocenie slownika z 29 cechami liczbowymi
    return calculate_features(*analyze_video(sciezka_filmu))


def save_plot(df, name):
    #generuje i zapisuje wykresy
    folder = RESULTS_DIR / 'wykresy' / 'facial_landmarks'
    folder.mkdir(parents=True, exist_ok=True)
    plot_df = df.copy()
    mask = np.zeros(len(df), dtype=bool)
    for seg in valid_segments(df.valid_geometry.to_numpy(dtype=bool)):
        mask[seg] = True
    plot_df.loc[~mask, GEOMETRY] = np.nan

    fig, axes = plt.subplots(5, 2, figsize=(13, 12), sharex=True)
    for ax, metric in zip(axes.flat, GEOMETRY + ['yaw', 'pitch']):
        ax.plot(plot_df.czas_s, plot_df[metric])
        ax.set_title(metric)
        ax.grid(alpha=0.3)
    fig.supxlabel('Time [s]')
    fig.suptitle(f'Facial landmark stability V2 - {name}')
    fig.tight_layout()
    fig.savefig(folder / f'{name}.png', dpi=150)
    plt.close(fig)


def data_directory():
    #odczytuje sciezke do folderu
    cfg = ROOT / 'config.local.yaml'
    if cfg.exists():
        import yaml
        path = Path(yaml.safe_load(cfg.read_text(encoding='utf-8'))['dane']).expanduser()
        return path if path.is_absolute() else ROOT / path
    return ROOT / 'data'


def main():
    folder = RESULTS_DIR / 'klatki' / 'facial_landmarks'
    folder.mkdir(parents=True, exist_ok=True)
    videos = sorted(data_directory().glob('*.mp4'))
    if not videos:
        print('No video files found.')
        return
    results, diagnostics = [], []
    for i, video in enumerate(videos, 1):
        start = perf_counter()
        print(f'[{i}/{len(videos)}] {video.name}')
        try:
            df, shapes = analyze_video(video)
            features = calculate_features(df, shapes)
            df.to_csv(folder / f'{video.stem}.csv', index=False, encoding='utf-8')
            save_plot(df, video.stem)
            quality = quality_diagnostics(df)
            results.append(dict(plik=video.name, osoba=video.stem.split('_')[0].lower(),
                                typ='ai' if '_ai_' in video.stem.lower() else 'real', **features))
            elapsed = perf_counter() - start
            diagnostics.append(dict(plik=video.name, total_frames=len(df),
                                    face_frames=int(df.detection_source.ne('missing').sum()),
                                    processing_time_s=elapsed,
                                    **quality))
            print(f'  Valid geometry: {features["facial_landmarks_valid_rate"]:.1%}; {elapsed:.1f} s')
        except Exception as error:
            print(f'  Error: {error}')
    if results:
        pd.DataFrame(results).to_csv(RESULTS_DIR / 'features_facial_landmarks.csv', index=False, encoding='utf-8')
        pd.DataFrame(diagnostics).to_csv(RESULTS_DIR / 'processing_facial_landmarks.csv', index=False, encoding='utf-8')
    print(f'Analyzed videos: {len(results)}/{len(videos)}')


if __name__ == '__main__':
    main()


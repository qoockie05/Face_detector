from pathlib import Path
from time import perf_counter
import cv2
import dlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Informacje
# Celem metody jest sprawdzenie, czy oswietlenie twarzy zmienia sie naturalnie.
# Porownujemy jasnosc czola, policzkow, nosa i brody w kolejnych klatkach.
# Badamy, czy swiatlo i cienie zmieniaja sie w spojny sposob.
# Nagrania AI moga wykazywac nagle zmiany jasnosci lub zbyt gladkie przejscia.
# Zwracamy 31 cech liczbowych do dalszego rozrozniania nagran REAL i AI.

# Wnioski
# Udało się obliczyć wszystkie 31 cech dla 12 nagrań.
# Średni udział poprawnie przeanalizowanych klatek wyniósł 47,42%.
# Nagrania AI wykazywały średnio mniejsze zmiany jasności
# oraz mniejszą intensywność migotania obrazu.
# W nagraniach AI zaobserwowano większe różnice jasności między policzkami.
# Średnia jasność twarzy była podobna w nagraniach REAL i AI.
# Duże obroty głowy ograniczają liczbę poprawnych pomiarów.
# Wyniki wskazują, że analiza zmian oświetlenia może pomóc
# w odróżnianiu nagrań rzeczywistych od wygenerowanych przez AI.



ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == 'features' else Path(__file__).resolve().parent
RESULTS_DIR = ROOT / 'results_lighting'
MODEL_PATH = ROOT / 'models' / 'shape_predictor_68_face_landmarks.dat'
DETECTION_MAX_SIZE, TRACKING_MIN_QUALITY, MAX_TRACKING_FRAMES = 640, 7.0, 15
MAX_YAW, MAX_PITCH, MAX_REPROJECTION_ERROR = 25.0, 25.0, .08
POSE_THRESHOLDS = (20, 25, 30, 35)
TARGET_FPS = 25.0
REGIONS = ('forehead', 'left_cheek', 'right_cheek', 'nose', 'chin')
METRICS = REGIONS + ('brightness', 'asymmetry', 'regional_contrast', 'relative_change', 'flicker')

POSE_INDICES = [30, 8, 36, 45, 48, 54]
MODEL_POINTS = np.array([(0, 0, 0), (0, 330, 65), (-225, -170, 135), (225, -170, 135), (-150, 150, 125), (150, 150, 125)], dtype=np.float64)


def scale_rect(rect, src, dst):
    #Przelicza wspolrzedne prostokata na twarzy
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


def estimate_pose(points, shape, face, previous):
    #oblicza dokladnosc obliczonego polozenia glowy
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


def measure_lighting(gray, points, preview=False):
    #normalizuje polozenie i rozmiar twarzy do obrazu -> wyznacza piec obszarow skory (czolo, oba policzki, nos i brode)
    left, right = points[36:42].mean(0), points[42:48].mean(0)
    axis = right - left
    distance = np.linalg.norm(axis)
    if distance < 8:
        return None
    center = (left + right) / 2
    matrix = cv2.getRotationMatrix2D(tuple(center), np.degrees(np.arctan2(axis[1], axis[0])), 60 / distance)
    matrix[:, 2] += np.array([80, 65]) - center
    image = cv2.warpAffine(gray, matrix, (160, 180)) / 255.0
    support = cv2.warpAffine(np.ones_like(gray), matrix, (160, 180), flags=cv2.INTER_NEAREST)
    pts = cv2.transform(points[None].astype(np.float32), matrix)[0]
    # Small elliptical patches anchored to facial geometry.
    centers = [pts[17:27].mean(0) + [0, -13],
               pts[[2, 31, 39, 48]].mean(0), pts[[14, 35, 42, 54]].mean(0),
               pts[[29, 30]].mean(0), pts[[8, 57]].mean(0)]
    values, dark, bright = [], [], []
    overlay = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) if preview else None
    for name, center, axes in zip(REGIONS, centers, [(16, 7), (9, 8), (9, 8), (5, 7), (10, 5)]):
        mask = np.zeros(image.shape, np.uint8)
        cv2.ellipse(mask, tuple(np.round(center).astype(int)), axes, 0, 0, 360, 1, -1)
        if mask.sum() < 30 or np.any((mask > 0) & (support == 0)):
            return None
        pixels = image[mask > 0]
        values.append(float(np.median(pixels)))
        dark.append(float(np.mean(pixels <= 5 / 255)))
        bright.append(float(np.mean(pixels >= 250 / 255)))
        if overlay is not None:
            xy = tuple(np.round(center).astype(int))
            cv2.ellipse(overlay, xy, axes, 0, 0, 360, (0, 255, 0), 1)
            cv2.putText(overlay, name, (max(0, xy[0]-20), max(10, xy[1]-9)), cv2.FONT_HERSHEY_SIMPLEX, .28, (0, 255, 0), 1)
    return np.array(values), max(dark), max(bright), overlay


def analyze_video(video_path, preview_dir=None):
    #analizuje film i wyznacza 68 punktow. odrzuca bledne klatki i oblicza jasnosc, asymetrie i kontrast
    tracker = FaceTracker(dlib.get_frontal_face_detector())
    predictor = dlib.shape_predictor(str(MODEL_PATH))
    cap = cv2.VideoCapture(str(video_path))
    rows, previous = [], None
    previews = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid video or FPS')
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face, source = tracker.get_face(gray)
            row = dict(klatka=len(rows), czas_s=len(rows)/fps, detection_source=source,
                       rejection_reason='missing_face', pitch=np.nan, yaw=np.nan, reprojection_error=np.nan, dark_fraction=np.nan, bright_fraction=np.nan, **dict.fromkeys(METRICS, np.nan))
            pose, vals = None, None
            if face is not None:
                lm = predictor(gray, face)
                points = np.array([(lm.part(i).x, lm.part(i).y) for i in range(68)], dtype=float)
                pose = estimate_pose(points, gray.shape, face, previous)
                row['rejection_reason'] = 'pose_failed'
                if pose is not None:
                    err, (pitch, yaw, _), _, _ = pose
                    row.update(pitch=pitch, yaw=yaw, reprojection_error=err)
                    row['rejection_reason'] = 'reprojection' if err > MAX_REPROJECTION_ERROR else 'pose_limit'
                    if err <= MAX_REPROJECTION_ERROR and abs(pitch) <= MAX_PITCH and abs(yaw) <= MAX_YAW:
                        vals = measure_lighting(gray, points, preview_dir is not None and previews < 5 and (not previews or len(rows) >= last_preview + max(1, round(fps))))
                        row['rejection_reason'] = 'invalid_region'
            previous = (pose[2], pose[3]) if pose and pose[0] <= MAX_REPROJECTION_ERROR else None
            if vals is not None:
                vals, dark, bright, overlay = vals
                mean = vals.mean()
                row.update(zip(REGIONS, vals))
                row.update(brightness=mean, asymmetry=abs(vals[1]-vals[2]), regional_contrast=vals.std(), rejection_reason='accepted', dark_fraction=dark, bright_fraction=bright)
                if overlay is not None:
                    preview_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(preview_dir / f'{len(rows):05d}.png'), overlay)
                    previews += 1
                    last_preview = len(rows)
            rows.append(row)
    finally:
        cap.release()
    if not rows:
        raise ValueError('No decoded frames')
    return pd.DataFrame(rows)


def temporal_segments(df):
    #dzieli zaakceptowane klatki na ciagle fragmenty nagrania
    idx = np.flatnonzero(df.rejection_reason.eq('accepted').to_numpy())
    return [seg for seg in np.split(idx, np.where(np.diff(idx) > 1)[0]+1) if len(seg)]


def temporal_values(df):
    #oblicza szybkosc wzglednych zmian oswietlenia poszczegolnych obszarow twarzy oraz gwaltownosc zmian ogolnej jasnosci
    changes, flicker = [], []
    for seg in temporal_segments(df):
        if len(seg) < 3:
            continue
        times = df.czas_s.to_numpy()[seg]
        vals = df.loc[seg, list(REGIONS)].to_numpy()
        grid = np.arange(times[0], times[-1]+1e-9, 1/TARGET_FPS)
        if len(grid) < 3:
            continue
        vals = np.column_stack([np.interp(grid, times, col) for col in vals.T])
        mean = vals.mean(axis=1)
        relative = vals - mean[:, None]
        changes.extend(np.abs(np.diff(relative, axis=0)).mean(axis=1)*TARGET_FPS)
        flicker.extend(np.abs(np.diff(mean, n=2))*TARGET_FPS**2)
        # Map temporal measurements back to original frames for local plots only.
        for name, t, v in [('relative_change', grid[1:], np.abs(np.diff(relative, axis=0)).mean(axis=1)*TARGET_FPS), ('flicker', grid[2:], np.abs(np.diff(mean, n=2))*TARGET_FPS**2)]:
            keep = (times >= t[0]) & (times <= t[-1])
            df.loc[seg[keep], name] = np.interp(times[keep], t, v)
    return {'relative_change': np.asarray(changes), 'flicker': np.asarray(flicker)}


def quality_diagnostics(df):
    #oblicza statystyki jakosci analizy
    counts = df.rejection_reason.value_counts()
    result = {reason: int(counts.get(reason, 0)) for reason in ('accepted','missing_face','pose_failed','reprojection','pose_limit','invalid_region')}
    quality = df.reprojection_error.le(MAX_REPROJECTION_ERROR)
    for limit in POSE_THRESHOLDS:
        result[f'pose_gate_rate_{limit}'] = float((quality & df.pitch.abs().le(limit) & df.yaw.abs().le(limit)).mean())
    result.update(valid_rate=float(df.rejection_reason.eq('accepted').mean()), segments=len(temporal_segments(df)), short_segments=sum(len(seg)<3 for seg in temporal_segments(df)), mean_dark_fraction=df.dark_fraction.mean(), mean_bright_fraction=df.bright_fraction.mean(), dark_frames=int(df.dark_fraction.gt(.1).sum()), bright_frames=int(df.bright_fraction.gt(.1).sum()))
    return result


def calculate_features(df):
    #oblicza srednia, odchylenie standardowe dla kazdego z 9. parametrow oswietlenia
    result = {'lighting_valid_rate': float(df.rejection_reason.eq('accepted').mean())}
    temporal = temporal_values(df)
    for metric in METRICS:
        values = temporal[metric] if metric in temporal else df[metric].dropna().to_numpy()
        for name, func in [('mean', np.mean), ('std', np.std), ('p95', lambda x: np.percentile(x, 95))]:
            result[f'lighting_{metric}_{name}'] = float(func(values)) if len(values) else None
    return result


def licz(sciezka_filmu: str) -> dict:
    #przyjmuje sciezke do filmu i przeprowadza analize
    return calculate_features(analyze_video(sciezka_filmu))


def save_plot(df, name):
    #generuje i zapisuje wykresy
    folder = RESULTS_DIR / 'wykresy' / 'lighting'
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(5, 2, figsize=(12, 12), sharex=True)
    for ax, metric in zip(axes.flat, METRICS):
        ax.plot(df.czas_s, df[metric])
        ax.set_title(metric)
        ax.grid(alpha=.3)
    fig.supxlabel('Time [s]')
    fig.tight_layout()
    fig.savefig(folder / f'{name}.png', dpi=150)
    plt.close(fig)


def data_directory():
    #odczytuje sciezke
    cfg = ROOT / 'config.local.yaml'
    if cfg.exists():
        import yaml
        path = Path(yaml.safe_load(cfg.read_text(encoding='utf-8'))['dane']).expanduser()
        return path if path.is_absolute() else ROOT / path
    return ROOT / 'data'


def main():
    folder = RESULTS_DIR / 'klatki' / 'lighting'
    folder.mkdir(parents=True, exist_ok=True)
    results, diagnostics = [], []
    videos = sorted(data_directory().glob('*.mp4'))
    for video in videos:
        start = perf_counter()
        try:
            df = analyze_video(video, RESULTS_DIR / "local_previews" / video.stem)
            features = calculate_features(df)
            df.to_csv(folder / f'{video.stem}.csv', index=False)
            save_plot(df, video.stem)
            results.append(dict(plik=video.name, osoba=video.stem.split('_')[0].lower(), typ='ai' if '_ai_' in video.stem.lower() else 'real', **features))
            diagnostics.append(dict(plik=video.name, total_frames=len(df), processing_time_s=perf_counter()-start, **quality_diagnostics(df)))
            print(video.name, features['lighting_valid_rate'])
        except Exception as error:
            print(video.name, error)
    if results:
        pd.DataFrame(results).to_csv(RESULTS_DIR / 'features_lighting.csv', index=False)
        pd.DataFrame(diagnostics).to_csv(RESULTS_DIR / 'processing_lighting.csv', index=False)
    print(f'Analyzed videos: {len(results)}/{len(videos)}')


if __name__ == '__main__':
    main()

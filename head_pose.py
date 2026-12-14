from pathlib import Path
from time import perf_counter
import cv2
import dlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

# Informacje
# Celem metody jest sprawdzenie, czy ruchy głowy na nagraniu są naturalne.
# Wykorzystujemy 6 punktów charakterystycznych twarzy oraz model 3D głowy.
# Sprawdzamy, w którą stronę i pod jakim kątem obraca się głowa.
# Analizujemy ruchy góra-dół (Pitch), lewo-prawo (Yaw) oraz przechylenie (Roll).
# Badamy szybkość obrotów, przyspieszenie oraz gwałtowność zmian ruchu.
# Ograniczamy wpływ błędów pomiarowych poprzez filtrowanie wyników.
# Głowa wygenerowana przez AI może poruszać się zbyt płynnie,
# wykonywać nienaturalne obroty lub gwałtownie zmieniać swoje położenie.
# Zwracamy 19 cech liczbowych, które pomogą odróżnić nagranie
# rzeczywiste od wygenerowanego przez AI.

# Wnioski
# Udało się obliczyć wszystkie 19 cech dla 12 nagrań.
# Średni udział poprawnych pomiarów orientacji głowy wyniósł 93,96%.
# Śledzenie twarzy pozwoliło ograniczyć liczbę brakujących pomiarów.
# Filtrowanie sygnału ograniczyło wpływ nagłych błędów pomiarowych.
# Nagrania AI wykazywały średnio mniejszą dynamikę przechylenia głowy (Roll).
# Zaobserwowano mniejszą prędkość, przyspieszenie i gwałtowność przechyleń.
# Prędkość obrotów głowy lewo-prawo (Yaw) była podobna w obu grupach.



ROOT = Path(__file__).resolve().parent
if ROOT.name == 'features':
    ROOT = ROOT.parent
DATA_DIR = ROOT / 'data'
RESULTS_DIR = ROOT / 'results'
MODEL_PATH = ROOT / 'models' / 'shape_predictor_68_face_landmarks.dat'

DETECTION_MAX_SIZE = 640
DETECTION_UPSAMPLE = 0
FALLBACK_UPSAMPLE = 1
TRACKING_MIN_QUALITY = 7.0
MAX_TRACKING_FRAMES = 15
MAX_REPROJECTION_ERROR = 0.08
TARGET_FPS = 25.0
MEDIAN_WINDOW = 3
SMOOTHING_WINDOW = 7
SMOOTHING_POLYORDER = 2
ANGLE_NAMES = ['pitch', 'yaw', 'roll']
METRIC_NAMES = ['mean', 'std', 'range', 'velocity', 'acceleration', 'jerk']

face_detector = dlib.get_frontal_face_detector()
landmark_predictor = dlib.shape_predictor(str(MODEL_PATH))
LANDMARK_INDICES = [30, 8, 36, 45, 48, 54] #nos, podbrodek, zewnetrzny kacik oka, drugi kacik oka, kacik ust, drugi kacik ust

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, 330.0, 65.0),
    (-225.0, -170.0, 135.0),
    (225.0, -170.0, 135.0),
    (-150.0, 150.0, 125.0),
    (150.0, 150.0, 125.0)],
    dtype=np.float64)

def resize_for_detection(gray):
    #zmniejszam rozdzielczosc klatki detektora
    height, width = gray.shape[:2]
    scale = min(1.0, DETECTION_MAX_SIZE / max(width, height))
    if scale < 1.0:
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray

def scale_rectangle(rectangle, source_shape, target_shape):
    #przeliczenie wspolrzednych prostokata wokol twarzy na inne rozdzielczosci
    source_height, source_width = source_shape[:2]
    target_height, target_width = target_shape[:2]
    scale_x = target_width / source_width
    scale_y = target_height / source_height
    left = max(0, round(rectangle.left() * scale_x))
    top = max(0, round(rectangle.top() * scale_y))
    right = min(target_width - 1, round(rectangle.right() * scale_x))
    bottom = min(target_height - 1, round(rectangle.bottom() * scale_y))
    if right <= left or bottom <= top:
        return None
    return dlib.rectangle(left, top, right, bottom)

def detect_face(gray, small_gray):
    #wykrywanie twarzy
    attempts = [(small_gray, DETECTION_UPSAMPLE), (small_gray, FALLBACK_UPSAMPLE)]
    if small_gray.shape != gray.shape:
        attempts.append((gray, 0))
    for image, upsample in attempts:
        faces = face_detector(image, upsample)
        if len(faces):
            face = max(faces, key=lambda rect: rect.width() * rect.height()) #jesli jest kilka twarzy to wybieramy najwieksza
            return scale_rectangle(face, image.shape, gray.shape)
    return None

class FaceTracker:
#klasa do sledzenia twarzy
    def __init__(self):
        self.tracker = None
        self.tracking_frames = 0

    def reset(self):
        self.tracker = None
        self.tracking_frames = 0

    def start(self, small_gray, face, original_shape):
        small_face = scale_rectangle(face, original_shape, small_gray.shape)
        if small_face is None:
            self.reset()
            return
        self.tracker = dlib.correlation_tracker()
        self.tracker.start_track(small_gray, dlib.drectangle(small_face))
        self.tracking_frames = 0

    def update(self, small_gray, original_shape):
        if self.tracker is None:
            return None
        if self.tracking_frames >= MAX_TRACKING_FRAMES:
            self.reset()
            return None
        quality = self.tracker.update(small_gray)
        if quality < TRACKING_MIN_QUALITY:
            self.reset()
            return None
        position = self.tracker.get_position()
        face = scale_rectangle(position, small_gray.shape, original_shape)
        if face is None:
            self.reset()
            return None
        self.tracking_frames += 1
        return face

    def get_face(self, gray):
        #rozwaza czy wybrac tracking czy detection
        small_gray = resize_for_detection(gray)
        face = detect_face(gray, small_gray)
        if face is not None:
            self.start(small_gray, face, gray.shape)
            return (face, 'detected')
        face = self.update(small_gray, gray.shape)
        if face is not None:
            return (face, 'tracked')
        return (None, 'missing')

def calculate_reprojection_error(image_points, rotation_vector, translation_vector, camera_matrix, distortion_coefficients, face):
    #sprawdza jak obliczona orientacja glowy pasuje do wykrytych punktow twarzy
    projected_points, _ = cv2.projectPoints(MODEL_POINTS, rotation_vector, translation_vector, camera_matrix, distortion_coefficients)
    projected_points = projected_points.reshape(-1, 2)
    differences = image_points - projected_points
    squared_distances = np.sum(differences ** 2, axis=1)
    rmse = np.sqrt(np.mean(squared_distances))
    face_diagonal = np.hypot(face.width(), face.height())
    if face_diagonal <= 0:
        return np.inf
    return float(rmse / face_diagonal)

def estimate_head_pose(gray, face, previous_rotation=None, previous_translation=None):
    #obliczenie orientacji glowy
    landmarks = landmark_predictor(gray, face)
    image_points = np.array([(landmarks.part(index).x, landmarks.part(index).y) for index in LANDMARK_INDICES], dtype=np.float64)
    height, width = gray.shape[:2]
    focal_length = width
    camera_matrix = np.array([[focal_length, 0, width / 2], [0, focal_length, height / 2], [0, 0, 1]], dtype=np.float64)
    distortion_coefficients = np.zeros((4, 1), dtype=np.float64)
    candidates = []
    guesses = [{}]
    if previous_rotation is not None and previous_translation is not None:
        guesses.append(dict(rvec=previous_rotation.copy(), tvec=previous_translation.copy(), useExtrinsicGuess=True))
    for guess in guesses:
        try:
            success, rotation, translation = cv2.solvePnP(MODEL_POINTS, image_points, camera_matrix,
                distortion_coefficients, flags=cv2.SOLVEPNP_ITERATIVE, **guess)
            if success:
                candidates.append((rotation, translation))
        except cv2.error:
            pass
    best_result = None
    best_error = np.inf
    for rotation, translation in candidates:
        if not np.all(np.isfinite(rotation)):
            continue
        if not np.all(np.isfinite(translation)):
            continue
        rotation_matrix, _ = cv2.Rodrigues(rotation)
        camera_points = rotation_matrix @ MODEL_POINTS.T + translation.reshape(3, 1)
        if np.any(camera_points[2] <= 0):
            continue
        error = calculate_reprojection_error(image_points, rotation, translation, camera_matrix, distortion_coefficients, face)
        if not np.isfinite(error):
            continue
        angles = np.array(cv2.RQDecomp3x3(rotation_matrix)[0], dtype=float)
        if not np.all(np.isfinite(angles)):
            continue
        if error < best_error:
            best_error = error
            best_result = {'angles': angles, 'rotation': rotation, 'translation': translation, 'error': error}
    return best_result

def analyze_video(video_path):
    #analiza calego nagrania
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f'Cannot open video: {video_path}')
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError('Invalid video FPS.')
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    tracker = FaceTracker()
    previous_rotation = None
    previous_translation = None
    results = []
    frame_index = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face, detection_source = tracker.get_face(gray)
            row = {'klatka': frame_index, 'czas_s': frame_index / fps, **dict.fromkeys([f'{a}_raw' for a in ANGLE_NAMES] + ANGLE_NAMES, np.nan),
                'reprojection_error': np.nan, 'detection_source': detection_source, 'valid_pose': False}
            pose = estimate_head_pose(gray, face, previous_rotation, previous_translation) if face is not None else None
            previous_rotation = previous_translation = None
            if pose is not None:
                angles = dict(zip(ANGLE_NAMES, map(float, pose['angles'])))
                row.update({f'{a}_raw': value for a, value in angles.items()})
                row['reprojection_error'] = pose['error']
                if pose['error'] <= MAX_REPROJECTION_ERROR:
                    row.update(angles, valid_pose=True)
                    previous_rotation, previous_translation = (pose['rotation'], pose['translation'])
            results.append(row)
            frame_index += 1
            if frame_index % 50 == 0:
                print(f'  Frames: {frame_index}/{total_frames}')
    finally:
        capture.release()
    columns = ['klatka', 'czas_s', 'pitch_raw', 'yaw_raw', 'roll_raw', 'pitch', 'yaw', 'roll', 'reprojection_error', 'detection_source', 'valid_pose']
    dataframe = pd.DataFrame(results, columns=columns)
    return (dataframe, fps)

def get_valid_segments(values):
    #funkcja dzieli pomiary na ciagle fragmenty w ktorych nie ma brakujacych wartosci -> jezeli brakuje kilku klatek to nie powinnam obliczac predkosci pomiedzy ostatnim pomiarem przed przerwa a pierwszy pomiarem po przerwie
    valid_indices = np.flatnonzero(np.isfinite(values))
    if len(valid_indices) == 0:
        return []
    return np.split(valid_indices, np.where(np.diff(valid_indices) > 1)[0] + 1)

def process_signal(values, times):
    #przygotwanie sygnalu do obliczenia cech liczbowych
    processed_segments = []
    for segment in get_valid_segments(values):
        if len(segment) < 2:
            continue
        segment_times = times[segment]
        segment_values = np.rad2deg(np.unwrap(np.deg2rad(values[segment])))
        new_times = np.arange(segment_times[0], segment_times[-1] + 1e-09, 1.0 / TARGET_FPS)
        if len(new_times) < 2:
            continue
        new_values = np.interp(new_times, segment_times, segment_values)
        if len(new_values) >= MEDIAN_WINDOW:
            new_values = median_filter(new_values, size=MEDIAN_WINDOW, mode='nearest')
        window = min(SMOOTHING_WINDOW, len(new_values))
        if window % 2 == 0:
            window -= 1
        if window > SMOOTHING_POLYORDER:
            new_values = savgol_filter(new_values, window_length=window, polyorder=SMOOTHING_POLYORDER)
        processed_segments.append((new_times, new_values))
    return processed_segments

def add_filtered_signals(dataframe):
    #dodanie do tabeli wynikow przefiltrowanych wartosci pitch, yaw, roll
    times = dataframe['czas_s'].to_numpy(dtype=float)
    for angle in ANGLE_NAMES:
        values = dataframe[angle].to_numpy(dtype=float)
        filtered = np.full(len(dataframe), np.nan)
        segments = process_signal(values, times)
        for segment_times, segment_values in segments:
            mask = (times >= segment_times[0]) & (times <= segment_times[-1]) & np.isfinite(values)
            filtered[mask] = np.interp(times[mask], segment_times, segment_values)
        dataframe[f'{angle}_filtered'] = filtered
    return dataframe

def calculate_features(dataframe, fps):
    #oblicza srednia, odchyleniea, zakres ruchu, predkosc, przyspieszenie,szarpniecia na podstawie cech liczbowych opisujacych ruch glowy
    features = {'head_pose_detection_rate': None}
    features.update({f'head_pose_{angle}_{metric}': None for angle in ANGLE_NAMES for metric in METRIC_NAMES})
    if dataframe.empty:
        return features
    features['head_pose_detection_rate'] = float(dataframe['valid_pose'].mean())
    times = dataframe['czas_s'].to_numpy(dtype=float)
    for angle in ANGLE_NAMES:
        samples = {metric: [] for metric in METRIC_NAMES[3:]}
        angle_values = []
        for _, values in process_signal(dataframe[angle].to_numpy(dtype=float), times):
            angle_values.extend(values)
            derivative = values
            for metric in METRIC_NAMES[3:]:
                if len(derivative) < 2:
                    break
                derivative = np.diff(derivative) * TARGET_FPS
                samples[metric].extend(np.abs(derivative))
        prefix = f'head_pose_{angle}_'
        if angle_values:
            for metric, function in zip(METRIC_NAMES[:3], (np.mean, np.std, np.ptp)):
                features[prefix + metric] = float(function(angle_values))
        for metric, values in samples.items():
            if values:
                features[prefix + metric] = float(np.mean(values))
    return features

def licz(sciezka_filmu: str) -> dict:
    #przyjmuje sciezke do filmu, przeprowadza analize i zwraca cechy liczbowe
    dataframe, fps = analyze_video(sciezka_filmu)
    return calculate_features(dataframe, fps)

def save_plot(dataframe, video_name):
    #generuje i zapisuje wykresy pitch,yaw,roll
    output_dir = RESULTS_DIR / 'wykresy' / 'head_pose'
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True)
    for index, angle in enumerate(ANGLE_NAMES):
        axes[index].plot(dataframe['czas_s'], dataframe[f'{angle}_raw'], color='gray', alpha=0.45, label='Raw')
        axes[index].plot(dataframe['czas_s'], dataframe[f'{angle}_filtered'], color='blue', linewidth=1.5, label='Filtered')
        axes[index].set_ylabel(f'{angle.capitalize()} [deg]')
        axes[index].legend()
        axes[index].grid(alpha=0.3)
    axes[3].plot(dataframe['czas_s'], dataframe['reprojection_error'], color='orange', label='Reprojection error')
    axes[3].axhline(MAX_REPROJECTION_ERROR, color='red', linestyle='--', label='Quality threshold')
    axes[3].set_ylabel('Normalized error')
    axes[3].set_xlabel('Time [s]')
    axes[3].legend()
    axes[3].grid(alpha=0.3)
    figure.suptitle(f'Head Pose V3 - {video_name}')
    figure.tight_layout()
    figure.savefig(output_dir / f'{video_name}.png', dpi=150)
    plt.close(figure)

def main():
    start_time = perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frames_dir = RESULTS_DIR / 'klatki' / 'head_pose'
    frames_dir.mkdir(parents=True, exist_ok=True)
    video_files = sorted(DATA_DIR.glob('*.mp4'))
    if not video_files:
        print('No video files found.')
        return
    all_results = []
    processing_results = []
    print('=' * 60)
    print('HEAD POSE ANALYSIS V3')
    print('=' * 60)
    print(f'Videos found: {len(video_files)}')
    print(f'Target FPS: {TARGET_FPS}')
    print(f'Detection size: {DETECTION_MAX_SIZE}px')
    print()
    for index, video_path in enumerate(video_files, start=1):
        video_start_time = perf_counter()
        print(f'[{index}/{len(video_files)}] Analyzing: {video_path.name}')
        try:
            dataframe, fps = analyze_video(video_path)
            features = calculate_features(dataframe, fps)
            dataframe = add_filtered_signals(dataframe)
            person = video_path.stem.split('_')[0].lower()
            video_type = 'ai' if '_ai_' in video_path.stem.lower() else 'real'
            dataframe.to_csv(frames_dir / f'{video_path.stem}.csv', index=False, encoding='utf-8')
            save_plot(dataframe, video_path.stem)
            processing_time = perf_counter() - video_start_time
            counts = dataframe['detection_source'].value_counts()
            detected_frames, tracked_frames, missing_frames = (int(counts.get(source, 0)) for source in ('detected', 'tracked', 'missing'))
            valid_frames = int(dataframe['valid_pose'].sum())
            rejected_frames = int((dataframe['yaw_raw'].notna() & ~dataframe['valid_pose'].astype(bool)).sum())
            errors = dataframe['reprojection_error'].dropna()
            mean_error = float(errors.mean()) if len(errors) else None
            detection_rate = features['head_pose_detection_rate']
            all_results.append({'plik': video_path.name, 'osoba': person, 'typ': video_type, **features})
            processing_results.append({'plik': video_path.name, 'fps': fps, 'target_fps': TARGET_FPS, 'total_frames': len(dataframe), 'detected_frames': detected_frames, 'tracked_frames': tracked_frames, 'missing_frames': missing_frames, 'valid_frames': valid_frames, 'rejected_frames': rejected_frames, 'mean_reprojection_error': mean_error, 'detection_rate': detection_rate, 'processing_time_s': processing_time})
            print('  Analysis completed.')
            print(f'  Detected frames: {detected_frames}')
            print(f'  Tracked frames: {tracked_frames}')
            print(f'  Missing frames: {missing_frames}')
            print(f'  Rejected poses: {rejected_frames}')
            if detection_rate is not None:
                print(f'  Valid pose rate: {detection_rate * 100:.2f}%')
            print(f'  Processing time: {processing_time:.2f} s')
        except Exception as error:
            print(f'  Error: {error}')
        print()
    if all_results:
        pd.DataFrame(all_results).to_csv(RESULTS_DIR / 'features_head_pose.csv', index=False, encoding='utf-8')
        pd.DataFrame(processing_results).to_csv(RESULTS_DIR / 'processing_head_pose.csv', index=False, encoding='utf-8')
    total_time = perf_counter() - start_time
    print('=' * 60)
    print(f'Analyzed videos: {len(all_results)}/{len(video_files)}')
    print(f'Total processing time: {total_time:.2f} s')
    print(f'Total processing time: {total_time / 60:.2f} min')
    print('=' * 60)
if __name__ == '__main__':
    main()

from pathlib import Path
from time import perf_counter
import cv2
import dlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

# Informacje
# Celem metody jest sprawdzenie, czy na twarzy wystepuja regularne zmiany koloru.
# Zmiany te moga wynikac z przeplywu krwi pod skora.
# Analizujemy czolo i oba policzki, wykorzystujac kanaly RGB.
# Algorytmy POS i CHROM ograniczaja wplyw zmian oswietlenia.
# Laczymy widma krotkich fragmentow, bez sklejania przebiegow.
# Sprawdzamy regularnosc i spojnosc sygnalu pomiedzy obszarami twarzy.
# Brak sygnalu nie oznacza automatycznie, ze film zostal wygenerowany przez AI.

# Wnioski
# Udało się oszacować puls dla 7 z 12 nagrań.
# Uzyskano 12 cech opisujących sygnał pulsacyjny i jego jakość.
# Wykryte sygnały wykazują niską spójność pomiędzy obszarami skóry.
# Krótkie nagrania i ruch głowy utrudniają uzyskanie wiarygodnych wyników.
# Nie zaobserwowano jednoznacznych różnic pomiędzy nagraniami REAL i AI.



ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == 'features' else Path(__file__).resolve().parent
RESULTS_DIR = ROOT / 'results_rppg'
MODEL_PATH = ROOT / 'models' / 'shape_predictor_68_face_landmarks.dat'
DETECTION_MAX_SIZE, TRACKING_MIN_QUALITY, MAX_TRACKING_FRAMES = 640, 7.0, 15
MAX_YAW, MAX_PITCH, MAX_REPROJECTION_ERROR = 45., 45., .08
MAX_GAP = .2
MIN_FRAGMENT = 2.0
FREQUENCIES = np.linspace(.7, 3., 116)
POSE_THRESHOLDS = (30, 35, 40, 45)
TARGET_FPS, MIN_SECONDS, POS_SECONDS = 25., 4., 1.6
LOW, HIGH = .7, 3.
REGIONS = ('forehead', 'left_cheek', 'right_cheek')
RGB_COLUMNS = [f'{r}_{c}' for r in REGIONS for c in 'rgb']
POSE_INDICES = [30, 8, 36, 45, 48, 54]
MODEL_POINTS = np.array([(0,0,0),(0,330,65),(-225,-170,135),(225,-170,135),(-150,150,125),(150,150,125)], dtype=float)

def scale_rect(rect, src, dst):
    #przelicza wspolrzedne prostokata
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
    #oblicza dokładność położenia głowy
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


def measure_rgb(frame, points):
    #normalizuje rozmiar twarzy do 160x180.
    left, right = points[36:42].mean(0), points[42:48].mean(0)
    axis = right - left
    distance = np.linalg.norm(axis)
    if distance < 8:
        return None
    center = (left + right) / 2
    matrix = cv2.getRotationMatrix2D(tuple(center), np.degrees(np.arctan2(axis[1], axis[0])), 60 / distance)
    matrix[:, 2] += np.array([80, 65]) - center
    image = cv2.warpAffine(frame, matrix, (160, 180))
    support = cv2.warpAffine(np.ones(frame.shape[:2], np.uint8), matrix, (160,180), flags=cv2.INTER_NEAREST)
    pts = cv2.transform(points[None].astype(np.float32), matrix)[0]
    centers = [pts[17:27].mean(0)+[0,-13], pts[[2,31,39,48]].mean(0), pts[[14,35,42,54]].mean(0)]
    values = []
    for center, axes in zip(centers, [(16,7),(9,8),(9,8)]):
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.ellipse(mask, tuple(np.round(center).astype(int)), axes, 0, 0, 360, 1, -1)
        if mask.sum() < 30 or np.any((mask > 0) & (support == 0)):
            values.extend([np.nan]*3)
            continue
        pixels = image[mask > 0][:, ::-1]
        if np.mean(np.any((pixels <= 5) | (pixels >= 250), axis=1)) > .1:
            values.extend([np.nan]*3)
        else:
            values.extend(pixels.mean(0) / 255.)
    return values


def analyze_video(video_path):
    #analizuje film klatka po klatce, wyznacza 60 punktow
    tracker = FaceTracker(dlib.get_frontal_face_detector())
    predictor = dlib.shape_predictor(str(MODEL_PATH))
    cap = cv2.VideoCapture(str(video_path))
    rows, previous = [], None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps < 8:
            raise ValueError('Invalid video or FPS below 8')
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face, source = tracker.get_face(gray)
            row = dict(klatka=len(rows), czas_s=len(rows)/fps, detection_source=source, rejection_reason='missing_face', pitch=np.nan, yaw=np.nan, reprojection_error=np.nan, **dict.fromkeys(RGB_COLUMNS, np.nan))
            pose = None
            if face is not None:
                lm = predictor(gray, face)
                points = np.array([(lm.part(i).x,lm.part(i).y) for i in range(68)], dtype=float)
                pose = estimate_pose(points, gray.shape, face, previous)
                row['rejection_reason'] = 'pose_failed'
                if pose is not None:
                    err, (pitch,yaw,_), _, _ = pose
                    row.update(pitch=pitch,yaw=yaw,reprojection_error=err)
                    row['rejection_reason'] = 'reprojection' if err > MAX_REPROJECTION_ERROR else 'pose_limit'
                    if err <= MAX_REPROJECTION_ERROR and abs(pitch)<=MAX_PITCH and abs(yaw)<=MAX_YAW:
                        values = measure_rgb(frame, points)
                        row['rejection_reason'] = 'invalid_region'
                        if values is not None and np.isfinite(values).any():
                            row.update(zip(RGB_COLUMNS,values))
                            row['rejection_reason'] = 'accepted'
            previous = (pose[2],pose[3]) if pose and pose[0]<=MAX_REPROJECTION_ERROR else None
            rows.append(row)
    finally:
        cap.release()
    if not rows:
        raise ValueError('No decoded frames')
    return pd.DataFrame(rows)


def pulse_projection(rgb, fs, method):
    #wyodrebnia potencjalne sygnalu pulsacyjne ze zmian kolorow skory
    length = round(POS_SECONDS * fs)
    out, weights = np.zeros(len(rgb)), np.zeros(len(rgb))
    for start in range(len(rgb)-length+1):
        window = rgb[start:start+length]
        means = window.mean(0)
        if np.any(means <= 1e-8):
            continue
        r,g,b = (window/means).T - 1
        if method == 'POS':
            x,y = g-b,g+b-2*r
            sign = 1
        else:
            x,y = 3*r-2*g,1.5*r+g-1.5*b
            sign = -1
        if np.std(y) <= 1e-10:
            continue
        h = x + sign*np.std(x)/np.std(y)*y
        taper = np.maximum(np.hanning(length), .05)
        out[start:start+length] += (h-h.mean())*taper
        weights[start:start+length] += taper
    if np.any(weights == 0):
        return None
    return out/weights


def irregular_spectrum(t, x):
    #analiza czestotliwosci sygnalu zawierajacego niereguarne rozmieszczone pomiary -> ktore czestotliwosci dominuja w sygnale
    x = signal.detrend(x)
    if np.std(x) < 1e-9:
        return None
    p = signal.lombscargle(t-t[0], x, 2*np.pi*FREQUENCIES, normalize=True)
    return p/p.sum() if np.isfinite(p).all() and p.sum()>0 else None


def region_segments(df, region):
    #dzieli pomiaru danego obszaru skory na osobne fragmenty
    t = df.czas_s.to_numpy()
    rgb = df[[f'{region}_{c}' for c in 'rgb']].to_numpy()
    idx = np.flatnonzero(np.isfinite(rgb).all(axis=1))
    if len(t) < 2 or not len(idx):
        return []
    dt = np.median(np.diff(t))
    breaks = np.where(np.diff(t[idx]) - dt > MAX_GAP + 1e-8)[0] + 1
    return [s for s in np.split(idx, breaks) if len(s)]


def calculate_features(df):
    #oblicza szacowany puls, regularność i spójność sygnałów., zwraca cechy liczbowe i przebiegu sygnałów
    names = ('dominant_frequency','estimated_bpm','signal_power','snr','spectral_entropy','autocorrelation','regional_correlation','frequency_difference','chrom_frequency','pos_chrom_difference')
    result = {'rppg_valid_rate': float(df.rejection_reason.eq('accepted').mean()), 'rppg_usable_rate': 0.}
    result.update({f'rppg_{n}': None for n in names})
    t = df.czas_s.to_numpy()
    native = 1/np.median(np.diff(t)) if len(t)>1 else TARGET_FPS
    fs = min(TARGET_FPS,native)
    used = np.zeros(len(df),bool)
    traces, regional, chrom_spectra, powers, acs = [], [], [], [], []
    aligned = np.full((3,len(df)),np.nan)
    for i,region in enumerate(REGIONS):
        rgb = df[[f'{region}_{c}' for c in 'rgb']].to_numpy()
        fragments = []
        for seg in region_segments(df,region):
            duration = t[seg[-1]]-t[seg[0]]
            if duration < MIN_FRAGMENT or len(seg)/native < .8*duration:
                continue
            grid = np.arange(t[seg[0]],t[seg[-1]]+1e-9,1/fs)
            values = np.column_stack([np.interp(grid,t[seg],c) for c in rgb[seg].T])
            pulse = pulse_projection(values,fs,'POS')
            chrom = pulse_projection(values,fs,'CHROM')
            if pulse is None:
                continue
            # Use only actual timestamps inside the resampling grid.
            ids = seg[t[seg]<=grid[-1]+1e-9]
            x = np.interp(t[ids],grid,pulse)
            p = irregular_spectrum(t[ids],x)
            if p is None:
                continue
            cp = irregular_spectrum(t[ids],np.interp(t[ids],grid,chrom)) if chrom is not None else None
            pose = np.maximum(np.abs(df.pitch.to_numpy()[ids]),np.abs(df.yaw.to_numpy()[ids]))
            speed = np.abs(np.diff(df.yaw.to_numpy()[ids]))/np.diff(t[ids]) + np.abs(np.diff(df.pitch.to_numpy()[ids]))/np.diff(t[ids])
            weight = len(ids)/native * np.mean(np.clip(1-pose/90,.5,1)) / (1+np.mean(speed)/90)
            fragments.append((ids,x,p,cp,weight,grid,pulse))
        if sum(len(f[0])/native for f in fragments)<MIN_SECONDS:
            continue
        weights = [f[4] for f in fragments]
        regional.append((np.average([f[2] for f in fragments],axis=0,weights=weights),sum(weights)))
        for ids,x,p,cp,w,grid,pulse in fragments:
            used[ids]=True
            aligned[i,ids]=x
            traces.append((region,t[ids],x))
            if cp is not None: chrom_spectra.append((cp,w))
            sos=signal.butter(3,[LOW,HIGH],btype='bandpass',fs=fs,output='sos')
            filtered=signal.sosfiltfilt(sos,pulse)
            powers.append((np.mean(filtered**2),w))
            lag=round(fs/FREQUENCIES[np.argmax(p)])
            if len(filtered)>lag+3 and np.std(filtered[:-lag])>1e-10 and np.std(filtered[lag:])>1e-10:
                acs.append((np.corrcoef(filtered[:-lag],filtered[lag:])[0,1],w))

    def avg(items):
        #oblicza srednia wazona przekazanych wartosci
        return float(np.average([v for v,w in items],weights=[w for v,w in items])) if items else None
    if regional:
        p=np.average([v for v,w in regional],axis=0,weights=[w for v,w in regional])
        f=float(FREQUENCIES[np.argmax(p)])
        near=np.abs(FREQUENCIES-f)<=.5
        q=p[p>0]
        result.update(rppg_usable_rate=float(used.mean()),rppg_dominant_frequency=f,rppg_estimated_bpm=60*f,rppg_signal_power=avg(powers),rppg_snr=float(10*np.log10((p[near].sum()+1e-12)/(p[~near].sum()+1e-12))),rppg_spectral_entropy=float(-np.sum(q*np.log(q))/np.log(len(p))),rppg_autocorrelation=avg(acs))
        if chrom_spectra:
            cp=np.average([v for v,w in chrom_spectra],axis=0,weights=[w for v,w in chrom_spectra])
            cf=float(FREQUENCIES[np.argmax(cp)])
            result.update(rppg_chrom_frequency=cf,rppg_pos_chrom_difference=abs(f-cf))
    correlations=[]
    for i in range(3):
        for j in range(i+1,3):
            idx=np.flatnonzero(np.isfinite(aligned[[i,j]]).all(axis=0))
            for seg in np.split(idx,np.where(np.diff(idx)>1)[0]+1):
                if len(seg)/native>=MIN_FRAGMENT:
                    x,y=aligned[i,seg],aligned[j,seg]
                    if np.std(x)>1e-9 and np.std(y)>1e-9:
                        correlations.append((np.corrcoef(x,y)[0,1],len(seg)))
    if sum(w for v,w in correlations)/native>=MIN_SECONDS:
        result['rppg_regional_correlation']=avg(correlations)
    if len(regional)>1:
        peaks=[FREQUENCIES[np.argmax(v)] for v,w in regional]
        result['rppg_frequency_difference']=float(np.mean([abs(x-y) for i,x in enumerate(peaks) for y in peaks[i+1:]]))
    return result,traces


def licz(sciezka_filmu: str) -> dict:
    #przyjmuje sciezke do pojedycnzego filmu i zwraca slownik 12 cech
    return calculate_features(analyze_video(sciezka_filmu))[0]


def save_plot(df,traces,name):
    #generuje wykresy i zapisuje
    folder = RESULTS_DIR/'wykresy'/'rppg'
    folder.mkdir(parents=True,exist_ok=True)
    fig,axes = plt.subplots(2,1,figsize=(11,6),sharex=True)
    for r in REGIONS:
        axes[0].plot(df.czas_s,df[f'{r}_g'],label=r)
    seen = set()
    for r,t,p in traces:
        axes[1].plot(t,p,label=r if r not in seen else None, color=f'C{REGIONS.index(r)}')
        seen.add(r)
    axes[0].set_ylabel('Green channel'); axes[1].set_ylabel('POS projection'); axes[1].set_xlabel('Time [s]')
    axes[0].legend()
    if traces: axes[1].legend()
    else: axes[1].text(.5,.5,'No usable continuous segment',transform=axes[1].transAxes,ha='center')
    fig.tight_layout(); fig.savefig(folder/f'{name}.png',dpi=150); plt.close(fig)


def data_directory():
    #odczytuje sciezke do folderu z nagraniami
    cfg = ROOT/'config.local.yaml'
    if cfg.exists():
        import yaml
        path = Path(yaml.safe_load(cfg.read_text(encoding='utf-8'))['dane']).expanduser()
        return path if path.is_absolute() else ROOT/path
    return ROOT/'data'


def main():
    folder = RESULTS_DIR/'klatki'/'rppg'
    folder.mkdir(parents=True,exist_ok=True)
    results,diagnostics = [],[]
    videos = sorted(data_directory().glob('*.mp4'))
    for video in videos:
        start = perf_counter()
        try:
            df = analyze_video(video)
            features,traces = calculate_features(df)
            df.to_csv(folder/f'{video.stem}.csv',index=False)
            save_plot(df,traces,video.stem)
            results.append(dict(plik=video.name,osoba=video.stem.split('_')[0].lower(),typ='ai' if '_ai_' in video.stem.lower() else 'real',**features))
            idx = np.flatnonzero(df.rejection_reason.eq('accepted').to_numpy())
            segments = np.split(idx,np.where(np.diff(idx)>1)[0]+1)
            longest = max((df.czas_s.iloc[s[-1]]-df.czas_s.iloc[s[0]] for s in segments if len(s)),default=0.)
            diagnostics.append(dict(plik=video.name,total_frames=len(df),processing_time_s=perf_counter()-start,valid_rate=features['rppg_valid_rate'],usable_rate=features['rppg_usable_rate'],usable_segments=len(traces),longest_segment_s=longest,**{r:int(df.rejection_reason.eq(r).sum()) for r in ('accepted','missing_face','pose_failed','reprojection','pose_limit','invalid_region')}))
            for limit in POSE_THRESHOLDS:
                diagnostics[-1][f'pose_gate_rate_{limit}'] = float((df.reprojection_error.le(MAX_REPROJECTION_ERROR) & df.pitch.abs().le(limit) & df.yaw.abs().le(limit)).mean())
            for region in REGIONS:
                segs = region_segments(df, region)
                diagnostics[-1][f'{region}_longest_s'] = max((df.czas_s.iloc[s[-1]]-df.czas_s.iloc[s[0]] for s in segs),default=0.)
                diagnostics[-1][f'{region}_usable_segments'] = sum(r == region for r,_,_ in traces)
            print(video.name,features['rppg_usable_rate'])
        except Exception as error:
            print(video.name,error)
    if results:
        pd.DataFrame(results).to_csv(RESULTS_DIR/'features_rppg.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(RESULTS_DIR/'processing_rppg.csv',index=False)
    print(f'Analyzed videos: {len(results)}/{len(videos)}')


if __name__ == '__main__':
    main()

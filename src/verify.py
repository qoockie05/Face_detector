import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

"""ładuje gotowy model InsightFace na CPU"""
def model_init():
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app

"""tutaj wczytujemy film, wybieramy 15 równomiernych klatek i wyciąga z nich wektory twarzy"""
def get_embeddings(app, video_path, num_frames=15):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, min(total, num_frames), dtype=int)

    embeddings = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            faces = app.get(frame)
            if faces:
                embeddings.append(faces[0].normed_embedding)

    cap.release()
    return embeddings

"""Tworzymy uśredniony i znormalizowany wzorzec osoby z filmu"""
def make_template(app, video_path, save_path):
    embs = get_embeddings(app, video_path)
    template = np.mean(embs, axis=0)
    template = template / np.linalg.norm(template)
    os.makedirs("templates", exist_ok=True)
    np.save(save_path, template)

"""Porównujemy film z zapisanym wzorcem"""
def verify_video(app, video_path, template_path, threshold=0.35):
    template = np.load(template_path)
    embs = get_embeddings(app, video_path)
    scores = [float(np.dot(e, template)) for e in embs]
    final = float(np.median(scores)) if scores else 0.0
    return scores, final, final >= threshold


if __name__ == "__main__":
    app=model_init()

    #tutaj jest zapisanie wzorca, jak jest wzorzec to mozna zakomentować
    make_template(app, "data/Natalia_2.mp4", "templates/Natalia.npy")
    #test
    scores, final, ok = verify_video(app, "data/Alicja_2.mp4", "templates/Natalia.npy")
    print("Klatki:", [round(s, 3) for s in scores])
    print("Wynik:", round(final, 3), "| Zaakceptowano:", ok)
# Budowanie listy par do ewaluacji weryfikatora

from __future__ import annotations
import re 
from pathlib import Path

# wzorzec: imie_N.mp4 - real, imie_ai_N.np4 - AI

FILENAME_PATTERN = re.compile(r"^(?P<person>[a-z]+)(?P<ai>_ai)?_(?P<number>\d+)\.mp4$")

def parse_video_name(path: Path) ->dict:
    """Rozkłada nazwę pliku na osobę, typ i numer."""
    match = FILENAME_PATTERN.match(path.name)
    if not match:
        raise ValueError(f"Nieprawidłowa nazwa pliku: {path.name}")
    return {
        "path": path,
        "person": match.group("person"),
        "is_fake": match.group("ai") is not None,  # True, jeśli w nazwie jest "_ai"
        "number": int(match.group("number")),
    }


# genuine - ta sama osoba
# impostor - inna osoba
# deepfake - podróbka osoby

GENUINE = "genuine"
IMPOSTOR = "impostor"
DEEPFAKE = "deepfake"

# numer nagrania, który jest wzorcem
TEMPLATE_NUMBER = 1

def build_pairs(data_dir: Path) -> list[dict]:
    """Tworzy wszystkie pary z plików"""
    # wczytujemy i rozkładamy nazwy plików
    videos = [parse_video_name(p) for p in sorted(data_dir.glob("*.mp4"))]

    # dzielimy na wzorce i testy
    templates = {
        v["person"]: v["path"]
        for v in videos
        if not v["is_fake"] and v["number"] == TEMPLATE_NUMBER
    }

    # test to wszystko co nie jest wzorcem
    test_videos = [v for v in videos if v["path"] not in templates.values()]

    # budowanie par
    pairs = []
    for template_person, template_path in templates.items():
        for test in test_videos:
            same_person = test["person"] == template_person

            if test["is_fake"]:
                if not same_person:
                    # np deepfake anny vs wzorzec natalii - pomijamy
                    continue
                group = DEEPFAKE
            elif same_person:
                group = GENUINE
            else:
                group = IMPOSTOR

            pairs.append({
                "template_person": template_person,
                "template_video": template_path,
                "test_video": test["path"],
                "group": group,
                "should_accept": group == GENUINE,
            })
    return pairs
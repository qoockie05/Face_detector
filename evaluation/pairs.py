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
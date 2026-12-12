from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    database: Path = HERE / 'data' / 'catalog.sqlite'
    checkpoint: Path = HERE.parent / 'best.pt'
    landmarks: Path = HERE / 'models' / 'hand_landmarker.task'
    frontend: Path = HERE / 'frontend' / 'dist'
    mock: bool = False
    camera: int = 0
    capture_backend: str = 'auto'
    motion_threshold: int = 3500
    confidence: float = .35
    dwell: float = .9
    torch_threads: int = 4

"""Checkpoint paths, also usable without the PyTorch runtime."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEM = 'antiuav_paper__learned_gumbel__s42'
BEST = ROOT / 'models' / f'{STEM}_best.pt'
NOVELTY = ROOT / 'models' / f'{STEM}_novelty_state.pt'
FORK = ROOT / 'vendor' / 'OSFormer'
ONNX_DIR = ROOT / 'models' / 'onnx'
ONNX_MODEL = ONNX_DIR / 'detector.onnx'
ONNX_SELECTOR = ONNX_DIR / 'selector.npz'


def missing_files():
    return [str(p.relative_to(ROOT)) for p in (BEST, NOVELTY, FORK / 'ultralytics') if not p.exists()]


def missing_onnx_files():
    return [str(p.relative_to(ROOT)) for p in (ONNX_MODEL, ONNX_SELECTOR) if not p.is_file()]

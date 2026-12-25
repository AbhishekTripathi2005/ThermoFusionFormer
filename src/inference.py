"""Inference from the exact notebook's saved detector and novelty state."""
from pathlib import Path
import os
import sys
import threading
import cv2
import numpy as np
import torch
from torch import nn
from .gapfilm import GapFiLMModulator
from .gumbel_selector import GumbelTemporalSelector
from .temporal_sampler import analyze_window

ROOT = Path(__file__).resolve().parents[1]
STEM = 'antiuav_paper__learned_gumbel__s42'
BEST = ROOT / 'models' / f'{STEM}_best.pt'
NOVELTY = ROOT / 'models' / f'{STEM}_novelty_state.pt'
FORK = ROOT / 'vendor' / 'OSFormer'


def missing_files():
    return [str(p.relative_to(ROOT)) for p in (BEST, NOVELTY, FORK / 'ultralytics') if not p.exists()]


def load_selector(path=NOVELTY):
    state = torch.load(path, map_location='cpu', weights_only=True)
    selector = GumbelTemporalSelector().eval()
    selector.load_state_dict(state['gumbel_selector'], strict=True)
    return selector


def learned_selection(rows, selector):
    cues = np.array([[r['mot'], r['qual'], r['red']] for r in rows], dtype=np.float32)
    device = next(selector.parameters()).device
    with torch.inference_mode():
        weights, logits = selector(torch.from_numpy(cues).unsqueeze(0).to(device), tau=0.4, hard=True)
    return int(weights.argmax(-1).item()), logits[0].cpu().numpy()


class Detector:
    def __init__(self, device=None, best=BEST, novelty=NOVELTY):
        if not (FORK / 'ultralytics').is_dir():
            raise FileNotFoundError('Install the OSFormer fork at vendor/OSFormer (see README).')
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.runtime' / 'ultralytics'))
        os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
        sys.path.insert(0, str(FORK))
        import ultralytics
        if not Path(ultralytics.__file__).resolve().is_relative_to(FORK.resolve()):
            raise RuntimeError('The v5 checkpoint requires the original OSFormer fork.')
        import dill
        from ultralytics.yolo.utils import ops
        self.ops = ops
        # This full-object checkpoint was serialized with dill by the original training runtime.
        ckpt = torch.load(best, map_location='cpu', weights_only=False, pickle_module=dill)
        self.net = (ckpt.get('ema') or ckpt['model']).float().to(self.device).eval()
        self.cube = bool(getattr(self.net.model[-1], 'cube', False))
        if int(getattr(self.net.model[-1], 'nc', 0)) != 1:
            raise ValueError('Expected a one-class UAV detection head.')
        state = torch.load(novelty, map_location='cpu', weights_only=True)
        self.selector = load_selector(novelty).to(self.device)
        self.film = nn.ModuleDict()
        self.gaps = None
        self.lock = threading.RLock()
        # Replace serialized notebook closures with local inference hooks. Restore the exact
        # sidecar parameters and verify every target key and channel dimension.
        for module in self.net.modules():
            for hooks in (module._forward_hooks, module._forward_pre_hooks):
                for hook_id, hook in list(hooks.items()):
                    if '_make_hook' in getattr(hook, '__qualname__', '') or '_pre_forward_hook' in getattr(hook, '__qualname__', ''):
                        hooks.pop(hook_id)
        film_state = state['gapfilm_layers']
        keys = sorted({key.split('.')[0] for key in film_state})
        if not keys:
            raise ValueError('GapFiLM state is empty.')
        targets = {}
        for key in keys:
            if key.startswith('neck_'):
                target = self.net.model[-int(key.split('_')[1])]
            else:
                matches = [m for name, m in self.net.named_modules() if name.replace('.', '_') == key]
                if len(matches) != 1:
                    raise ValueError(f'GapFiLM target {key} is missing or ambiguous.')
                target = matches[0]
            channels = film_state[f'{key}.net.2.weight'].shape[0] // 2
            self.film[key] = GapFiLMModulator(channels)
            targets[key] = target
        self.film.load_state_dict(film_state, strict=True)
        self.film.to(self.device).eval()
        for key, target in targets.items():
            def hook(module, inputs, output, key=key):
                if self.gaps is None:
                    raise RuntimeError('Temporal gap metadata was not supplied.')
                if not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[1] * 2 != self.film[key].net[-1].out_features:
                    raise ValueError(f'GapFiLM feature mismatch at {key}.')
                return self.film[key](output, self.gaps)
            target.register_forward_hook(hook)
        self.channels = keys

    @torch.inference_mode()
    def predict(self, frames, confidence=0.25, previous=None):
        if not 0 <= confidence <= 1:
            raise ValueError('Confidence must be between zero and one.')
        rows = analyze_window(frames, previous)
        index, logits = learned_selection(rows, self.selector)
        row = rows[index]
        h, w = frames[-1].shape[:2]
        ratio = min(640 / h, 640 / w)
        new_w, new_h = round(w * ratio), round(h * ratio)
        left, top = (640 - new_w) // 2, (640 - new_h) // 2
        stack = []
        for offset in row['offs']:
            image = frames[offset]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            padded = np.pad(resized, ((top, 640-new_h-top), (left, 640-new_w-left)), constant_values=114)
            stack.append(padded)
        tensor = torch.from_numpy(np.stack(stack)).unsqueeze(0).to(self.device).float().div_(255)
        with self.lock:
            self.gaps = torch.from_numpy(row['dt']).unsqueeze(0).to(self.device)
            try:
                raw = self.net(tensor)
                raw = raw[0] if isinstance(raw, (tuple, list)) else raw
                if raw.ndim != 3 or raw.shape[1] != (15 if self.cube else 5) or not torch.isfinite(raw).all():
                    raise ValueError(f'Expected finite UAV head output, got {tuple(raw.shape)}.')
                pred = self.ops.non_max_suppression(raw, conf_thres=confidence, iou_thres=0.45, cube=self.cube, mod=False)[0]
                # The fork's evaluation NMS returns repeated (t1,t2,t3) anchor boxes and class.
                boxes = (pred[:, 10:16] if self.cube else pred[:, :6]).clone().cpu().numpy()
            finally:
                self.gaps = None
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / ratio).clip(0, w)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / ratio).clip(0, h)
        return boxes, row, logits


if __name__ == '__main__':
    detector = Detector()
    frames = [np.zeros((256, 320, 3), np.uint8) for _ in range(9)]
    result, row, logits = detector.predict(frames)
    print(f'Checkpoint smoke test passed on {detector.device}; targets {detector.channels}; selected {row["offs"] + 1}; output {result.shape}')

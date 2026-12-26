"""CPU inference using a verified export of the original trained weights."""
import math
import threading
import cv2
import numpy as np
from .detection_input import prepare_triplet, restore_boxes
from .model_files import ONNX_MODEL, ONNX_SELECTOR
from .temporal_sampler import analyze_window


class ExportedSelector:
    def __init__(self, path=ONNX_SELECTOR):
        with np.load(path, allow_pickle=False) as state:
            self.w1 = state['mlp.0.weight']
            self.b1 = state['mlp.0.bias']
            self.w2 = state['mlp.2.weight']
            self.b2 = state['mlp.2.bias']
        if (self.w1.shape, self.b1.shape, self.w2.shape, self.b2.shape) != ((16,3),(16,),(1,16),(1,)):
            raise ValueError('Incompatible exported selector weights.')

    def select(self, rows):
        cues = np.array([[r['mot'], r['qual'], r['red']] for r in rows], dtype=np.float32)
        hidden = cues @ self.w1.T + self.b1
        hidden = hidden * np.float32(.5) * (1 + np.vectorize(math.erf, otypes=[np.float32])(hidden / np.float32(math.sqrt(2))))
        prior = .55 * cues[:, 0] + .35 * cues[:, 1] - .25 * cues[:, 2]
        logits = (hidden @ self.w2.T + self.b2).ravel() + prior
        return int(np.argmax(logits)), logits


def raw_to_boxes(raw, confidence):
    if raw.shape != (1, 5, 8400) or not np.isfinite(raw).all():
        raise ValueError('Incompatible detector output.')
    candidates = raw[0].T
    candidates = candidates[candidates[:, 4] > confidence]
    if not len(candidates):
        return np.empty((0, 6), dtype=np.float32)
    xywh = candidates[:, :4].copy()
    xywh[:, :2] -= xywh[:, 2:] / 2
    scores = candidates[:, 4]
    indices = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), confidence, .45), dtype=int).reshape(-1)[:300]
    selected = xywh[indices].copy()
    selected[:, 2:] += selected[:, :2]
    return np.column_stack((selected, scores[indices], np.zeros(len(indices), np.float32)))


class ONNXDetector:
    device = 'CPU (ONNX Runtime)'

    def __init__(self, model_path=ONNX_MODEL, selector_path=ONNX_SELECTOR):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=['CPUExecutionProvider'])
        if {item.name for item in self.session.get_inputs()} != {'image', 'gaps'}:
            raise ValueError('The exported graph must accept a triplet and temporal gaps.')
        self.selector = ExportedSelector(selector_path)
        self.lock = threading.Lock()

    def forward(self, image, gaps):
        with self.lock:
            return self.session.run(None, {'image': image, 'gaps': gaps})[0]

    def predict(self, frames, confidence=.25, previous=None):
        if not 0 <= confidence <= 1:
            raise ValueError('Confidence must be between zero and one.')
        rows = analyze_window(frames, previous)
        index, logits = self.selector.select(rows)
        row = rows[index]
        image, geometry = prepare_triplet(frames, row['offs'])
        raw = self.forward(image, row['dt'][None].astype(np.float32))
        return restore_boxes(raw_to_boxes(raw, confidence), geometry), row, logits

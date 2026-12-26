"""Export and numerically verify the owner's original detector for CPU hosting."""
import numpy as np
import torch
from src.inference import Detector, learned_selection
from src.model_files import ONNX_DIR, ONNX_MODEL, ONNX_SELECTOR
from src.onnx_inference import ONNXDetector
from src.temporal_sampler import analyze_window
from src.detection_input import prepare_triplet


class ExportGraph(torch.nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.net = detector.net
        self.film = detector.film
        self.detector = detector

    def forward(self, image, filtered, gaps):
        self.detector.gaps = gaps
        x, history = image, []
        for layer in self.net.model:
            if layer.f != -1:
                x = history[layer.f] if isinstance(layer.f, int) else [x if j == -1 else history[j] for j in layer.f]
            # The legacy FFT stage has no ONNX equivalent needed here. The exact
            # computed filter output is supplied as a separate tracing input.
            x = filtered if layer.i == 1 else layer(x)
            history.append(x if layer.i in self.net.save else None)
        return x[0] if isinstance(x, (tuple, list)) else x


def main():
    torch.set_num_threads(1)
    detector = Detector('cpu')
    if detector.cube or type(detector.net.model[1]).__name__ != 'Fliter':
        raise ValueError('Unexpected detector architecture for this verified exporter.')
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(ONNX_SELECTOR, **{k: v.detach().cpu().numpy() for k, v in detector.selector.state_dict().items()})
    rng = np.random.default_rng(42)
    inputs = rng.integers(0, 256, (1, 3, 640, 640), dtype=np.uint8).astype(np.float32) / 255
    image = torch.from_numpy(inputs)
    gaps = torch.tensor([[.25, .25]])
    graph = ExportGraph(detector).eval()
    with torch.inference_mode():
        filtered = detector.net.model[1](image)
        torch.onnx.export(graph, (image, filtered, gaps), str(ONNX_MODEL),
                          opset_version=18, input_names=['image','filtered','gaps'],
                          output_names=['boxes'], dynamo=False, do_constant_folding=True)

    exported = ONNXDetector()
    # An additional filter input would mean the trained prediction graph uses
    # the FFT branch. ONNXDetector rejects that architecture explicitly.
    frames = []
    for t in range(9):
        frame = np.zeros((180, 320), np.uint8) + 30
        frame[85:90, 30+t*10:35+t*10] = 220
        frames.append(frame)
    rows = analyze_window(frames)
    expected_index, expected_logits = learned_selection(rows, detector.selector)
    index, logits = exported.selector.select(rows)
    np.testing.assert_allclose(logits, expected_logits, atol=1e-6)
    assert index == expected_index
    prepared, _ = prepare_triplet(frames, rows[index]['offs'])
    cases = [(inputs, np.array([[.25, .25]], np.float32)),
             (prepared, rows[index]['dt'][None].astype(np.float32)),
             (prepared, np.array([[.875, .125]], np.float32))]
    for batch, gap in cases:
        with torch.inference_mode():
            detector.gaps = torch.from_numpy(gap)
            expected = detector.net(torch.from_numpy(batch))
            expected = expected[0] if isinstance(expected, (tuple, list)) else expected
            expected = expected.numpy()
        actual = exported.forward(batch, gap)
        np.testing.assert_allclose(actual[:, :4], expected[:, :4], rtol=2e-4, atol=.08)
        np.testing.assert_allclose(actual[:, 4:], expected[:, 4:], rtol=2e-4, atol=2e-5)
    print('ONNX export verified against original checkpoint on three image/gap inputs and trained selector logits.')


if __name__ == '__main__':
    main()

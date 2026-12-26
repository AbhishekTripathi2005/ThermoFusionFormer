"""Shared preprocessing for the trained detector's 640-pixel triplet input."""
import cv2
import numpy as np


def prepare_triplet(frames, offsets):
    h, w = frames[-1].shape[:2]
    ratio = min(640 / h, 640 / w)
    new_w, new_h = round(w * ratio), round(h * ratio)
    left, top = (640 - new_w) // 2, (640 - new_h) // 2
    stack = []
    for offset in offsets:
        image = frames[offset]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        stack.append(np.pad(resized, ((top, 640-new_h-top), (left, 640-new_w-left)), constant_values=114))
    image = np.stack(stack)[None].astype(np.float32) / np.float32(255)
    return image, (h, w, ratio, left, top)


def restore_boxes(boxes, geometry):
    h, w, ratio, left, top = geometry
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / ratio).clip(0, w)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / ratio).clip(0, h)
    return boxes

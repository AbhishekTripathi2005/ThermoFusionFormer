"""Temporal candidate features and scores ported from notebook v5, cells 4 and 13."""
import math
import zlib
import cv2
import numpy as np

T_WINDOW, S_FRAMES, MAX_GAP, DOWNSAMPLE, ROI_HALF, RANDOM_GAP_SEED = 9, 3, 4, 4, 12, 0
EQUAL_PATTERNS = {
    1: np.array([6, 7, 8]),  # 1-based: (7, 8, 9)
    2: np.array([4, 6, 8]),  # 1-based: (5, 7, 9)
    3: np.array([2, 5, 8]),  # 1-based: (3, 6, 9)
    4: np.array([0, 4, 8]),  # 1-based: (1, 5, 9) — OSFormer uniform reference
}

# Extended candidate set adding Asymmetric (Non-Uniform) Triplets
ASYM_PATTERNS = {
    **EQUAL_PATTERNS,
    5: np.array([0, 7, 8]),  # 1-based: (1, 8, 9) — long-range trajectory + immediate motion
    6: np.array([2, 7, 8]),  # 1-based: (3, 8, 9) — mid-range trajectory + immediate motion
}

# All 7 unique window offsets used across the 6 patterns: [0, 2, 4, 5, 6, 7, 8]
UNIQUE_7_OFFSETS = [0, 2, 4, 5, 6, 7, 8]
CANDIDATE_7CH_INDEX = [
    [4, 5, 6],  # Pattern 1: (6, 7, 8)
    [2, 4, 6],  # Pattern 2: (4, 6, 8)
    [1, 3, 6],  # Pattern 3: (2, 5, 8)
    [0, 2, 6],  # Pattern 4: (0, 4, 8)
    [0, 5, 6],  # Pattern 5: (0, 7, 8)
    [1, 5, 6],  # Pattern 6: (2, 7, 8)
]

MAXLAG = T_WINDOW - 1

def normalize01(x):
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-8 else (x - lo) / (hi - lo)

def topk_mean(a, frac):
    a = np.asarray(a, dtype=np.float32).ravel()
    k = max(1, int(math.ceil(frac * a.size)))
    return float(np.partition(a, a.size - k)[-k:].mean())

def compute_features(small):
    n = small.shape[0]
    motion = np.zeros(n, np.float32)
    quality = np.zeros(n, np.float32)
    clutter = np.zeros(n, np.float32)
    k3 = np.ones((3, 3), np.uint8)
    for t in range(n):
        x = small[t].astype(np.float32)
        mu, mu2 = cv2.blur(x, (7, 7)), cv2.blur(x * x, (7, 7))
        std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
        quality[t] = topk_mean(std, 0.05)
        clutter[t] = float(std.mean())
        if t > 0:
            motion[t] = topk_mean(cv2.dilate(cv2.absdiff(small[t], small[t - 1]), k3), 0.01)
    sim = np.full((MAXLAG + 1, n), np.nan, np.float32)
    flat = small.reshape(n, -1)
    for lag in range(1, MAXLAG + 1):
        if n > lag:
            d = np.abs(flat[lag:].astype(np.int16) - flat[:-lag].astype(np.int16)).mean(1)
            sim[lag, lag:] = 1.0 - d / 255.0
    return dict(motion=motion, quality=quality, clutter=clutter,
                bright=(flat.mean(1) / 255.0).astype(np.float32), sim=sim)

def to_small(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = g.shape
    return cv2.resize(g, (max(8, w // DOWNSAMPLE), max(8, h // DOWNSAMPLE)), interpolation=cv2.INTER_AREA)

def _anchor_roi(small_frame):
    ref = small_frame.astype(np.float32)
    res = ref - cv2.blur(ref, (11, 11))
    y, x = np.unravel_index(int(np.argmax(res)), res.shape)
    h, w = ref.shape
    return max(0, y - ROI_HALF), min(h, y + ROI_HALF + 1), max(0, x - ROI_HALF), min(w, x + ROI_HALF + 1)

def _roi_stats(small_all, sel, roi):
    y0, y1, x0, x1 = roi
    crops = [small_all[s][y0:y1, x0:x1].astype(np.float32) for s in sel]
    mot = np.mean([topk_mean(np.abs(crops[i + 1] - crops[i]), 0.05) for i in range(len(crops) - 1)])
    return float(mot), float(np.mean([c.std() for c in crops]))

def window_candidate_stats(F_dict, a, local=False, asym=False):
    pat_dict = ASYM_PATTERNS if asym else EQUAL_PATTERNS
    idx = np.arange(a - T_WINDOW + 1, a + 1)
    mn, qn = normalize01(F_dict['motion'][idx]), normalize01(F_dict['quality'][idx])
    rows = []
    for pid, offs in pat_dict.items():
        sel = idx[offs]
        sims = [F_dict['sim'][sel[j] - sel[i], sel[j]] for i in range(S_FRAMES) for j in range(i + 1, S_FRAMES)]
        dt1 = float(offs[1] - offs[0]) / MAXLAG
        dt2 = float(offs[2] - offs[1]) / MAXLAG
        rows.append(dict(gap=pid, offs=offs, mot=float(mn[offs].mean()), qual=float(qn[offs].mean()),
                         red=float(np.mean(sims)), dt=np.array([dt1, dt2], dtype=np.float32)))
    if local:
        roi = _anchor_roi(F_dict['small'][a])
        for r in rows:
            r['roi_mot'], r['roi_con'] = _roi_stats(F_dict['small'], idx[r['offs']], roi)
    return rows

def score_candidates(rows, spec):
    if spec.get('local'):
        m = normalize01([r['roi_mot'] for r in rows])
        q = normalize01([r['roi_con'] for r in rows])
    else:
        m = np.array([r['mot'] for r in rows], dtype=np.float32)
        q = np.array([r['qual'] for r in rows], dtype=np.float32)
    red = np.array([r['red'] for r in rows], dtype=np.float32)
    return spec['alpha'] * m + spec['beta'] * q - spec['gamma'] * red

def choose_offsets(spec, F_dict, a, key, trained_selector=None):
    # BUG FIX #1: Zero-cost early return for fixed and random policies (no wasted cue computation!)
    if spec['kind'] == 'fixed':
        g = spec['gap']
        offs = EQUAL_PATTERNS[g].tolist()
        dt = np.array([(offs[1] - offs[0]) / MAXLAG, (offs[2] - offs[1]) / MAXLAG], dtype=np.float32)
        return offs, g, None, dt, None, None

    if spec['kind'] == 'random':
        rs = np.random.RandomState(zlib.crc32(f'{RANDOM_GAP_SEED}:{key}:{a}'.encode()) & 0xFFFFFFFF)
        g = int(rs.randint(1, MAX_GAP + 1))
        offs = EQUAL_PATTERNS[g].tolist()
        dt = np.array([(offs[1] - offs[0]) / MAXLAG, (offs[2] - offs[1]) / MAXLAG], dtype=np.float32)
        return offs, g, None, dt, None, None

    asym = spec.get('asym', False)
    rows = window_candidate_stats(F_dict, a, local=spec.get('local', False), asym=asym)
    cand_cues = np.array([[r['mot'], r['qual'], r['red']] for r in rows], dtype=np.float32)
    cand_dts = np.array([r['dt'] for r in rows], dtype=np.float32)

    if spec.get('gumbel') and trained_selector is not None:
        import torch
        with torch.no_grad():
            c_t = torch.from_numpy(cand_cues).unsqueeze(0)
            w, logits = trained_selector(c_t, tau=0.4, hard=True)
            k = int(w.argmax(dim=-1).item())
            sc_val = float(logits[0, k].item())
    else:
        sc = score_candidates(rows, spec)
        k = int(np.argmax(sc))
        sc_val = float(sc[k])

    chosen = rows[k]
    return chosen['offs'].tolist(), chosen['gap'], sc_val, chosen['dt'], cand_cues, cand_dts



def analyze_window(frames, previous=None, local=False):
    if len(frames) != T_WINDOW or any(f.shape[:2] != frames[0].shape[:2] for f in frames):
        raise ValueError("Exactly nine equally sized infrared frames are required.")
    all_frames = [previous, *frames] if previous is not None else frames
    small = np.stack([to_small(f) for f in all_frames])
    features = compute_features(small)
    features["small"] = small
    return window_candidate_stats(features, len(small)-1, local=local, asym=True)

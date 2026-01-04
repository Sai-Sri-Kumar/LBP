import numpy as np
from src.config import IMAGE_SIZE

OFFSETS = [(-1, -1), (-1, 0), (-1, 1),( 0,  1), ( 1, 1), ( 1, 0),( 1, -1), ( 0,-1)]

def manual_lbp(gray):
    h, w = gray.shape
    lbp_img = np.zeros((h-2, w-2), dtype=np.uint8)
    for y in range(1, h-1):
        for x in range(1, w-1):
            center = gray[y, x]
            code = 0
            for idx, (dy, dx) in enumerate(OFFSETS):
                bit = 1 if gray[y+dy, x+dx] >= center else 0
                code |= (bit << (7 - idx))
            lbp_img[y-1, x-1] = code
    return lbp_img

def lbp_histogram(gray, grid_x=8, grid_y=8):
    if gray.shape != IMAGE_SIZE:
        raise ValueError(f"Expected image size {IMAGE_SIZE}, got {gray.shape}")
    lbp_img = manual_lbp(gray)
    h, w = lbp_img.shape
    hx, hy = w // grid_x, h // grid_y
    features = []
    for by in range(grid_y):
        for bx in range(grid_x):
            block = lbp_img[by*hy:(by+1)*hy, bx*hx:(bx+1)*hx]
            hist = np.bincount(block.ravel(), minlength=256).astype(np.float32)
            hist /= (hist.sum() + 1e-6)
            features.append(hist)
    return np.concatenate(features)

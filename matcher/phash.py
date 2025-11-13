from PIL import Image
import numpy as np
import os

def phash(img_path):
    img = Image.open(img_path).convert('L').resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(img)
    dct = np.fft.fft2(pixels)
    dctlow = dct[:8, :8]
    med = np.median(dctlow)
    hash_arr = dctlow > med
    return hash_arr.flatten()

def hamming_distance(a, b):
    return np.count_nonzero(a != b)

def phash_match(query_path, gallery_paths, topk=5):
    qh = phash(query_path)
    results = []
    for g in gallery_paths:
        gh = phash(g)
        dist = hamming_distance(qh, gh)
        results.append((g, dist))
    results.sort(key=lambda x: x[1])
    # 返回格式: (path, similarity)，距离越小相似度越高
    return [(g, max(0.0, 1.0 - (d / 64.0))) for g, d in results[:topk]]

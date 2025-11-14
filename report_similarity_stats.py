#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pickle
import numpy as np
from matcher.feature import calculate_similarity

# 加载特征库
feature_store_path = './feature_store/features.pkl'
with open(feature_store_path, 'rb') as f:
    features = pickle.load(f)

print('=' * 60)
print('SIMILARITY STATISTICS ANALYSIS')
print('=' * 60)

print(f'\nTotal images: {len(features)}')

# 获取所有特征（从(keypoints, descriptors)元组中提取descriptors）
all_features = []
for kpts, desc in features.values():
    if desc is not None:
        all_features.append(desc)

print(f'Valid features: {len(all_features)}')
if len(all_features) > 0:
    print(f'Feature dimension: {all_features[0].shape}')
else:
    print('ERROR: No valid features found')
    exit(1)

# 计算所有图片间的相似度
print('\nComputing similarity matrix (this may take a few minutes)...')
similarities = []

total_pairs = len(all_features) * (len(all_features) - 1) // 2
current = 0

for i in range(len(all_features)):
    for j in range(i + 1, len(all_features)):
        sim = calculate_similarity(all_features[i], all_features[j])
        similarities.append(sim)
        current += 1
        if current % 1000000 == 0:
            print(f'  Processed: {current}/{total_pairs} ({current*100//total_pairs}%)')

similarities = np.array(similarities)

print(f'\nComputed {len(similarities)} pairwise similarities\n')

# 计算统计指标
print('=' * 60)
print('BASIC STATISTICS')
print('=' * 60)
print(f'Mean similarity:     {np.mean(similarities):.6f}')
print(f'Median similarity:   {np.median(similarities):.6f}')
print(f'Max similarity:      {np.max(similarities):.6f}')
print(f'Min similarity:      {np.min(similarities):.6f}')
print(f'Std deviation:       {np.std(similarities):.6f}')
print(f'Variance:            {np.var(similarities):.6f}')

# 分位数
print('\n' + '=' * 60)
print('PERCENTILES')
print('=' * 60)
percentiles = [10, 25, 50, 75, 90, 95, 99]
for p in percentiles:
    val = np.percentile(similarities, p)
    print(f'{p:>2}th percentile: {val:.6f}')

# 区间分析
print('\n' + '=' * 60)
print('SIMILARITY RANGES DISTRIBUTION')
print('=' * 60)
bins = [0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
for i in range(len(bins)-1):
    count = np.sum((similarities >= bins[i]) & (similarities < bins[i+1]))
    percentage = count * 100.0 / len(similarities)
    bar_width = int(percentage / 2)
    bar = '█' * bar_width
    print(f'[{bins[i]:.2f}, {bins[i+1]:.2f}): {count:8d} ({percentage:5.2f}%) {bar}')

# 分类统计
print('\n' + '=' * 60)
print('SIMILARITY CATEGORIES')
print('=' * 60)

exact_matches = np.sum(similarities >= 0.9999)
print(f'Exact matches    (>=0.9999): {exact_matches:8d}')

very_high = np.sum((similarities >= 0.99) & (similarities < 0.9999))
print(f'Very high sim    [0.99, 0.9999): {very_high:8d}')

high_sim = np.sum((similarities >= 0.95) & (similarities < 0.99))
print(f'High sim         [0.95, 0.99):   {high_sim:8d}')

medium_high = np.sum((similarities >= 0.9) & (similarities < 0.95))
print(f'Medium-high sim  [0.9, 0.95):    {medium_high:8d}')

medium_sim = np.sum((similarities >= 0.8) & (similarities < 0.9))
print(f'Medium sim       [0.8, 0.9):     {medium_sim:8d}')

low_medium = np.sum((similarities >= 0.7) & (similarities < 0.8))
print(f'Low-medium sim   [0.7, 0.8):     {low_medium:8d}')

low_sim = np.sum(similarities < 0.7)
print(f'Low sim          (<0.7):         {low_sim:8d}')

print('\n' + '=' * 60)

# 推荐阈值
print('\nRECOMMENDED THRESHOLDS:')
print(f'Exact match:     0.999  (for identical images)')
print(f'High similarity: 0.95   (for very similar images)')
print(f'Medium sim:      0.85   (for reasonably similar images)')
print(f'Low sim:         0.75   (for loosely related images)')
print('=' * 60)

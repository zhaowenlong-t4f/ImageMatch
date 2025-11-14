#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pickle
import numpy as np
from matcher.feature import calculate_similarity
import sys
import io

# 确保输出使用 UTF-8
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 加载特征库
feature_store_path = './feature_store/features.pkl'
with open(feature_store_path, 'rb') as f:
    features = pickle.load(f)

print('=== 特征库统计分析 ===\n')
print(f'总图片数: {len(features)}')

# 获取所有特征（从(keypoints, descriptors)元组中提取descriptors）
all_features = []
for kpts, desc in features.values():
    if desc is not None:
        all_features.append(desc)

print(f'有效特征数: {len(all_features)}')
if len(all_features) > 0:
    print(f'特征维度: {all_features[0].shape}')
else:
    print('ERROR: 没有有效特征')
    sys.exit(1)

# 计算所有图片间的相似度
print('\n正在计算相似度矩阵（这可能需要几分钟）...')
similarities = []

total_pairs = len(all_features) * (len(all_features) - 1) // 2
current = 0

for i in range(len(all_features)):
    for j in range(i + 1, len(all_features)):
        sim = calculate_similarity(all_features[i], all_features[j])
        similarities.append(sim)
        current += 1
        if current % 100000 == 0:
            print(f'  已处理: {current}/{total_pairs} ({current*100//total_pairs}%)')

similarities = np.array(similarities)

print(f'\n已计算 {len(similarities)} 个图片对的相似度\n')

# 计算统计指标
print('=== 相似度统计指标 ===\n')
print(f'平均相似度: {np.mean(similarities):.6f}')
print(f'中位数相似度: {np.median(similarities):.6f}')
print(f'最大相似度: {np.max(similarities):.6f}')
print(f'最小相似度: {np.min(similarities):.6f}')
print(f'标准差: {np.std(similarities):.6f}')

# 分位数
print(f'\n分位数:')
print(f'  25分位数: {np.percentile(similarities, 25):.6f}')
print(f'  50分位数: {np.percentile(similarities, 50):.6f}')
print(f'  75分位数: {np.percentile(similarities, 75):.6f}')
print(f'  90分位数: {np.percentile(similarities, 90):.6f}')
print(f'  95分位数: {np.percentile(similarities, 95):.6f}')
print(f'  99分位数: {np.percentile(similarities, 99):.6f}')

# 区间分析
print(f'\n相似度区间分布:')
bins = [0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
for i in range(len(bins)-1):
    count = np.sum((similarities >= bins[i]) & (similarities < bins[i+1]))
    percentage = count * 100 / len(similarities)
    print(f'  [{bins[i]:.2f}, {bins[i+1]:.2f}): {count:6d} ({percentage:5.2f}%)')

# 精确匹配分析
exact_matches = np.sum(similarities >= 0.9999)
print(f'\n精确匹配 (>=0.9999): {exact_matches}')

high_sim = np.sum(similarities >= 0.95)
print(f'高度相似 (>=0.95): {high_sim}')

medium_sim = np.sum((similarities >= 0.8) & (similarities < 0.95))
print(f'中度相似 ([0.8, 0.95)): {medium_sim}')

low_sim = np.sum(similarities < 0.8)
print(f'低度相似 (<0.8): {low_sim}')

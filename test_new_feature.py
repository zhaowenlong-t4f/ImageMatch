#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from matcher.feature import extract_orb_features, calculate_similarity
import sys
import os

# 确保输出使用 UTF-8
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print('=== 测试特征提取 ===\n')

test_path = './test.png'
blood01_path = './gallery/C-叉鱼切图/UI_FishingGame_Blood_01.png'
blood02_path = './gallery/C-叉鱼切图/UI_FishingGame_Blood_02.png'

# 测试1: 完全相同的图
print('测试1: 完全相同的图 (test.png vs Blood_01.png)')
_, feat1 = extract_orb_features(test_path)
_, feat_blood01 = extract_orb_features(blood01_path)

if feat1 is not None and feat_blood01 is not None:
    print(f'  OK 特征提取成功: test.png 维度 {feat1.shape}')
    sim_exact = calculate_similarity(feat1, feat_blood01)
    print(f'  相似度: {sim_exact:.4f} ({sim_exact*100:.2f}%)')
    print(f'  预期: 1.0000 (100.00%)\n')
else:
    print(f'  FAIL 特征提取失败\n')

# 测试2: 形状相同，颜色不同
print('测试2: 形状相同颜色不同 (test.png 红色 vs Blood_02.png 黑色)')
_, feat_blood02 = extract_orb_features(blood02_path)

if feat1 is not None and feat_blood02 is not None:
    print(f'  OK 特征提取成功')
    sim_shape = calculate_similarity(feat1, feat_blood02)
    print(f'  相似度: {sim_shape:.4f} ({sim_shape*100:.2f}%)')
    print(f'  预期: >= 0.80 (形状相同但颜色不同)\n')
else:
    print(f'  FAIL 特征提取失败\n')

# 测试3: 形状不同的两个黑色图
print('测试3: 检查是否有NaN或Inf')
import numpy as np
if feat1 is not None:
    has_nan = np.any(np.isnan(feat1)) or np.any(np.isinf(feat1))
    print(f'  test.png 特征是否有NaN/Inf: {has_nan}')
if feat_blood01 is not None:
    has_nan = np.any(np.isnan(feat_blood01)) or np.any(np.isinf(feat_blood01))
    print(f'  Blood_01.png 特征是否有NaN/Inf: {has_nan}')
if feat_blood02 is not None:
    has_nan = np.any(np.isnan(feat_blood02)) or np.any(np.isinf(feat_blood02))
    print(f'  Blood_02.png 特征是否有NaN/Inf: {has_nan}')

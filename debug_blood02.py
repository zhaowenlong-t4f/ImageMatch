#!/usr/bin/env python3
import cv2
import numpy as np
from matcher.feature import _read_image_with_chinese_path, _extract_grayscale_features, calculate_similarity
from feature_store.feature_store import FeatureStore

# 加载特征存储
store = FeatureStore('./feature_store/features.pkl')
store.load()

# 加载查询图片
query_path = './test.png'
query_img = cv2.imread(query_path)
if query_img is None:
    print(f"无法读取: {query_path}")
else:
    print(f"查询图片: {query_path}, 大小: {query_img.shape}")
    query_feature = _extract_grayscale_features(query_img)
    print(f"查询特征: {query_feature.shape}")

# 查找 Blood_02
blood02_path = "./gallery/C-叉鱼切图/UI_FishingGame_Blood_02.png"
blood02_img = _read_image_with_chinese_path(blood02_path)
if blood02_img is None:
    print(f"无法读取: {blood02_path}")
else:
    print(f"\nBlood_02 图片: {blood02_path}, 大小: {blood02_img.shape}")
    blood02_feature = _extract_grayscale_features(blood02_img)
    print(f"Blood_02 特征: {blood02_feature.shape}")
    
    similarity = calculate_similarity(query_feature, blood02_feature)
    print(f"相似度: {similarity:.6f} ({similarity*100:.2f}%)")

# 计算所有相似度
similarities = []
for img_path, feature in store.features.items():
    if feature is not None:
        sim = calculate_similarity(query_feature, feature)
        similarities.append((sim, img_path))

# 排序
similarities.sort(reverse=True, key=lambda x: x[0])

# 找 Blood_02 的排名
for i, (sim, path) in enumerate(similarities):
    if 'Blood_02' in path:
        print(f"\nBlood_02 排名: #{i+1}, 相似度: {sim:.6f} ({sim*100:.2f}%)")
        break

# 前20个
print("\n前20个相似图片:")
for i, (sim, path) in enumerate(similarities[:20]):
    print(f"{i+1}. {path}: {sim:.6f} ({sim*100:.2f}%)")

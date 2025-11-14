import cv2
import numpy as np
from matcher.feature import _read_image_with_chinese_path, _extract_grayscale_features

# 测试两张完全不同颜色但形状相同的图片
img1_path = './test.png'
img2_path = './gallery/C-叉鱼切图\\UI_FishingGame_Blood_02.png'

print("=== 测试特征提取 ===\n")

# 测试图片1
print(f"提取特征: {img1_path}")
try:
    feat1 = _extract_grayscale_features(img1_path)
    if feat1 is not None:
        print(f"  ✓ 成功，特征维度: {feat1.shape}, dtype: {feat1.dtype}")
        print(f"  值范围: [{feat1.min():.4f}, {feat1.max():.4f}]")
        print(f"  NaN数量: {np.isnan(feat1).sum()}, Inf数量: {np.isinf(feat1).sum()}")
    else:
        print(f"  ✗ 失败，返回None")
except Exception as e:
    print(f"  ✗ 异常: {e}")

print()

# 测试图片2
print(f"提取特征: {img2_path}")
try:
    feat2 = _extract_grayscale_features(img2_path)
    if feat2 is not None:
        print(f"  ✓ 成功，特征维度: {feat2.shape}, dtype: {feat2.dtype}")
        print(f"  值范围: [{feat2.min():.4f}, {feat2.max():.4f}]")
        print(f"  NaN数量: {np.isnan(feat2).sum()}, Inf数量: {np.isinf(feat2).sum()}")
    else:
        print(f"  ✗ 失败，返回None")
except Exception as e:
    print(f"  ✗ 异常: {e}")

print()

# 如果两个特征都成功，测试相似度计算
if feat1 is not None and feat2 is not None:
    print("=== 测试相似度计算 ===\n")
    from matcher.feature import calculate_similarity
    
    try:
        sim = calculate_similarity(feat1.reshape(1, -1), feat2.reshape(1, -1))
        print(f"相似度: {sim:.6f} ({sim*100:.2f}%)")
    except Exception as e:
        print(f"✗ 相似度计算失败: {e}")

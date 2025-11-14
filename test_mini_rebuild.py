import os
import sys
from feature_store.feature_store import FeatureStore
from matcher.feature import extract_orb_features

# 测试处理少数几张图片
gallery_dir = './gallery/C-叉鱼切图'
feature_store_path = './feature_store/features_test.pkl'

print(f"测试特征库构建: {gallery_dir}\n")

# 获取该目录下的所有图片
images = []
for root, dirs, files in os.walk(gallery_dir):
    for fname in files:
        if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            images.append(os.path.join(root, fname))

print(f"找到 {len(images)} 张图片")

# 构建特征库
store = FeatureStore(feature_store_path)
store.features = {}

for i, img_path in enumerate(images[:5], 1):  # 只处理前5张
    try:
        kp, des = extract_orb_features(img_path)
        store.features[img_path] = (kp, des)
        status = "✓"
    except Exception as e:
        store.features[img_path] = (None, None)
        status = f"✗ {str(e)[:50]}"
    
    print(f"{i}. {os.path.basename(img_path):40s} {status}")

# 保存
store.save()
print(f"\n保存到: {feature_store_path}")

# 验证
import pickle
with open(feature_store_path, 'rb') as f:
    loaded = pickle.load(f)
    
print(f"验证: 特征数 = {len(loaded)}")
for path, (kp, des) in list(loaded.items())[:3]:
    print(f"  {os.path.basename(path):40s} des={'None' if des is None else des.shape}")

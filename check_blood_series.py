import pickle
import numpy as np
from matcher.feature import calculate_similarity, extract_orb_features

# 加载特征库
with open('./feature_store/features.pkl', 'rb') as f:
    features = pickle.load(f)

# 获取查询图片的特征
_, query_features = extract_orb_features('./test.png')

# 查找目标图片和其他相同系列的图片
target_paths = []
for path in features.keys():
    if 'UI_FishingGame_Blood' in path:
        target_paths.append(path)

target_paths.sort()

print(f"找到 {len(target_paths)} 张 UI_FishingGame_Blood 系列的图片\n")

results = []
for path in target_paths:
    feat = features[path]
    if feat[1] is not None:
        similarity = calculate_similarity(query_features, feat[1])
        results.append((path, similarity))
    else:
        results.append((path, 0.0))

results.sort(key=lambda x: x[1], reverse=True)

for i, (path, sim) in enumerate(results, 1):
    img_name = path.split('\\')[-1]
    print(f"{i}. {img_name}: {sim:.6f} ({sim*100:.2f}%)")

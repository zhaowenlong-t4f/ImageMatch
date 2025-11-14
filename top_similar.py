import pickle
import numpy as np
from matcher.feature import calculate_similarity, extract_orb_features

# 加载特征库
with open('./feature_store/features.pkl', 'rb') as f:
    features = pickle.load(f)

# 获取查询图片的特征
_, query_features = extract_orb_features('./test.png')

# 计算与所有图片的相似度
results = []
for path, feat in features.items():
    if feat[1] is not None:
        similarity = calculate_similarity(query_features, feat[1])
        results.append((path, similarity))

results.sort(key=lambda x: x[1], reverse=True)

print("相似度最高的20张图片:\n")
for i, (path, sim) in enumerate(results[:20], 1):
    img_name = path.split('\\')[-1]
    print(f"{i:2d}. {sim:.6f} ({sim*100:6.2f}%) - {img_name}")

# 检查有多少张图片相似度 >= 0.8389
high_sim_count = sum(1 for _, sim in results if sim >= 0.8389)
print(f"\n相似度 >= 83.89% 的图片数: {high_sim_count}")

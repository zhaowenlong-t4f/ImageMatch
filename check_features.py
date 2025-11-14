import pickle

with open('./feature_store/features.pkl', 'rb') as f:
    features = pickle.load(f)

print(f'特征总数: {len(features)}')

# 检查一个特征的结构
for i, (path, feat) in enumerate(features.items()):
    if i == 0:
        print(f'路径: {path}')
        print(f'特征类型: {type(feat)}')
        if isinstance(feat, tuple):
            print(f'元组长度: {len(feat)}')
            print(f'第0个元素类型: {type(feat[0])}')
            if len(feat) > 1:
                print(f'第1个元素类型: {type(feat[1])}')
                if hasattr(feat[1], 'shape'):
                    print(f'第1个元素shape: {feat[1].shape}')
        break

# 检查是否有目标图片
target = './gallery/C-叉鱼切图/UI_FishingGame_Blood_01.png'
if target in features:
    print(f'\n找到目标图片: {target}')
else:
    print(f'\n未找到目标图片: {target}')
    print('检查类似的路径:')
    for path in features.keys():
        if 'UI_FishingGame_Blood_01' in path:
            print(f'  找到: {path}')
            break

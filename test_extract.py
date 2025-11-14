from matcher.feature import extract_orb_features
import os

# 测试提取特征
test_path = './gallery/C-叉鱼切图\\UI_FishingGame_Blood_01.png'
print(f'测试路径: {test_path}')
print(f'文件存在: {os.path.exists(test_path)}')

kp, des = extract_orb_features(test_path)
print(f'特征提取结果: kp={kp}, des={type(des)}, des shape={des.shape if des is not None else None}')

# 测试另一个路径格式
test_path2 = './gallery/C-叉鱼切图/UI_FishingGame_Blood_01.png'
print(f'\n测试路径2: {test_path2}')
print(f'文件存在: {os.path.exists(test_path2)}')
kp2, des2 = extract_orb_features(test_path2)
print(f'特征提取结果: kp={kp2}, des={type(des2)}, des shape={des2.shape if des2 is not None else None}')

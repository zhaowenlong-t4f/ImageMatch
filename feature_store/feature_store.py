"""
特征持久化模块
"""

import os
import pickle

class FeatureStore:
    def __init__(self, store_path):
        self.store_path = store_path
        self.features = {}

    def load(self):
        """加载特征数据"""
        if os.path.exists(self.store_path):
            with open(self.store_path, 'rb') as f:
                self.features = pickle.load(f)
        else:
            self.features = {}
        return self.features

    def save(self, features=None):
        """保存特征数据"""
        if features is not None:
            self.features = features
        with open(self.store_path, 'wb') as f:
            pickle.dump(self.features, f)

    def update(self, changed_files, extract_func=None):
        """根据变更文件更新特征，extract_func为特征提取函数"""
        if extract_func is None:
            raise ValueError('extract_func 必须提供')
        for fpath in changed_files:
            self.features[fpath] = extract_func(fpath)
        self.save()

    def rebuild_all(self, gallery_dir, extract_func=None):
        """全量重建所有图库特征（递归遍历多级文件夹）"""
        if extract_func is None:
            raise ValueError('extract_func 必须提供')
        self.features = {}
        if not os.path.exists(gallery_dir):
            return
        count = 0
        # 递归遍历所有子目录
        for root, dirs, files in os.walk(gallery_dir):
            for fname in files:
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    fpath = os.path.join(root, fname)
                    self.features[fpath] = extract_func(fpath)
                    count += 1
        self.save()
        print(f'特征重建完成: {count} 张图片')

    # 别名方法，保持向后兼容
    def load_features(self):
        return self.load()

    def save_features(self, features=None):
        return self.save(features)

    def rebuild_features(self, gallery_dir, extract_func=None):
        return self.rebuild_all(gallery_dir, extract_func)

    def update_features(self, changed_files, extract_func=None):
        return self.update(changed_files, extract_func)

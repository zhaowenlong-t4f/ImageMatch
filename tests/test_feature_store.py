"""
feature_store/feature_store.py 单元测试
- 特征持久化与管理
- 增量更新与全量重建
- 异常处理
"""
import os
import pytest
import numpy as np
import cv2
import pickle
from pathlib import Path

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feature_store.feature_store import FeatureStore
from matcher.feature import extract_orb_features


class TestFeatureStoreInit:
    """FeatureStore 初始化测试"""
    
    @pytest.mark.unit
    def test_feature_store_init(self, feature_store_path):
        """测试 FeatureStore 初始化"""
        store = FeatureStore(feature_store_path)
        
        assert store is not None
        assert hasattr(store, 'store_path')
    
    @pytest.mark.unit
    def test_feature_store_path_creation(self, temp_dir):
        """测试特征存储路径创建"""
        store_path = os.path.join(temp_dir, "subdir", "features.pkl")
        store = FeatureStore(store_path)
        
        assert store is not None


class TestFeatureStoreSaveLoad:
    """保存与加载功能测试"""
    
    @pytest.mark.unit
    def test_save_and_load_empty(self, feature_store_path):
        """测试保存和加载空特征库"""
        store = FeatureStore(feature_store_path)
        features = {}
        
        store.save(features)
        
        assert os.path.exists(feature_store_path), "应创建特征文件"
        
        # 加载
        loaded = store.load()
        assert loaded == {}, "空特征库应加载为空字典"
    
    @pytest.mark.unit
    def test_save_and_load_with_features(self, feature_store_path, test_image):
        """测试保存和加载有特征的库"""
        store = FeatureStore(feature_store_path)
        
        # 提取特征
        keypoints, descriptors = extract_orb_features(test_image)
        
        if descriptors is not None:
            features = {
                test_image: descriptors,
                "other_image.jpg": np.random.randint(0, 256, (10, 32), dtype=np.uint8)
            }
            
            store.save_features(features)
            assert os.path.exists(feature_store_path)
            
            # 加载
            loaded = store.load_features()
            assert len(loaded) == 2, "应加载 2 个特征"
            assert test_image in loaded
    
    @pytest.mark.unit
    def test_load_nonexistent_file(self, temp_dir):
        """测试加载不存在的文件"""
        nonexistent_path = os.path.join(temp_dir, "nonexistent.pkl")
        store = FeatureStore(nonexistent_path)
        
        loaded = store.load_features()
        
        # 应该返回空字典或优雅处理
        assert loaded == {} or loaded is None or isinstance(loaded, dict)
    
    @pytest.mark.unit
    def test_load_corrupted_file(self, temp_dir):
        """测试加载损坏的 pkl 文件"""
        corrupted_path = os.path.join(temp_dir, "corrupted.pkl")
        
        # 写入非法的 pkl 数据
        with open(corrupted_path, 'wb') as f:
            f.write(b'corrupted_data_not_valid_pickle')
        
        store = FeatureStore(corrupted_path)
        loaded = store.load_features()
        
        # 应该优雅处理
        assert isinstance(loaded, dict) or loaded is None
    
    @pytest.mark.unit
    def test_overwrite_existing_features(self, feature_store_path):
        """测试覆盖现有特征"""
        store = FeatureStore(feature_store_path)
        
        # 第一次保存
        features1 = {"image1.jpg": np.ones((5, 32), dtype=np.uint8)}
        store.save_features(features1)
        
        # 第二次保存（覆盖）
        features2 = {"image2.jpg": np.zeros((5, 32), dtype=np.uint8)}
        store.save_features(features2)
        
        # 加载应该获得第二次保存的内容
        loaded = store.load_features()
        assert "image2.jpg" in loaded
        assert "image1.jpg" not in loaded or len(loaded) == 1


class TestFeatureRebuild:
    """全量重建功能测试"""
    
    @pytest.mark.unit
    def test_rebuild_features_from_gallery(self, gallery_dir, feature_store_path):
        """测试从图库重建特征"""
        store = FeatureStore(feature_store_path)
        
        store.rebuild_features(gallery_dir, extract_orb_features)
        
        assert os.path.exists(feature_store_path), "应创建特征文件"
        
        # 验证加载
        loaded = store.load_features()
        if gallery_dir and len(os.listdir(gallery_dir)) > 0:
            assert len(loaded) > 0, "应提取至少一个特征"
    
    @pytest.mark.unit
    def test_rebuild_empty_gallery(self, temp_dir, feature_store_path):
        """测试空图库的重建"""
        empty_gallery = os.path.join(temp_dir, "empty_gallery")
        os.makedirs(empty_gallery, exist_ok=True)
        
        store = FeatureStore(feature_store_path)
        store.rebuild_features(empty_gallery, extract_orb_features)
        
        loaded = store.load_features()
        assert loaded == {}, "空图库应产生空特征库"
    
    @pytest.mark.unit
    def test_rebuild_nonexistent_gallery(self, feature_store_path):
        """测试不存在的图库"""
        nonexistent_gallery = "/nonexistent/gallery"
        store = FeatureStore(feature_store_path)
        
        # 应该优雅处理
        store.rebuild_features(nonexistent_gallery, extract_orb_features)


class TestFeatureUpdate:
    """增量更新功能测试"""
    
    @pytest.mark.unit
    def test_update_features_new_files(self, gallery_dir, feature_store_path, temp_dir):
        """测试添加新文件的特征更新"""
        store = FeatureStore(feature_store_path)
        
        # 初始化特征
        store.rebuild_features(gallery_dir, extract_orb_features)
        initial_count = len(store.load_features())
        
        # 添加新图片
        new_img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        new_img_path = os.path.join(gallery_dir, "new_image.jpg")
        cv2.imwrite(new_img_path, new_img)
        
        # 更新
        new_files = [new_img_path]
        store.update_features(new_files, extract_orb_features)
        
        updated_count = len(store.load_features())
        assert updated_count >= initial_count, "特征数应增加或不变"
    
    @pytest.mark.unit
    def test_update_features_empty_list(self, feature_store_path):
        """测试更新空文件列表"""
        store = FeatureStore(feature_store_path)
        
        # 应该优雅处理
        store.update_features([], extract_orb_features)
    
    @pytest.mark.unit
    def test_update_with_invalid_files(self, feature_store_path):
        """测试更新包含无效文件"""
        store = FeatureStore(feature_store_path)
        
        invalid_files = ["/nonexistent/image.jpg"]
        # 应该优雅处理
        store.update_features(invalid_files, extract_orb_features)


class TestFeatureStorePersistence:
    """持久化特性测试"""
    
    @pytest.mark.unit
    def test_features_persist_across_instances(self, feature_store_path):
        """测试特征在不同实例间的持久化"""
        # 第一个实例保存
        store1 = FeatureStore(feature_store_path)
        features = {"img1.jpg": np.ones((5, 32), dtype=np.uint8)}
        store1.save_features(features)
        
        # 第二个实例加载
        store2 = FeatureStore(feature_store_path)
        loaded = store2.load_features()
        
        assert "img1.jpg" in loaded
        assert np.array_equal(loaded["img1.jpg"], features["img1.jpg"])
    
    @pytest.mark.unit
    def test_large_feature_set(self, feature_store_path):
        """测试大规模特征集合的保存与加载"""
        store = FeatureStore(feature_store_path)
        
        # 创建大量特征
        features = {
            f"image_{i}.jpg": np.random.randint(0, 256, (50, 32), dtype=np.uint8)
            for i in range(100)
        }
        
        store.save_features(features)
        loaded = store.load_features()
        
        assert len(loaded) == 100, "应保存和加载所有特征"


class TestFeatureStoreDifferentFormats:
    """不同特征格式的支持"""
    
    @pytest.mark.unit
    def test_store_numpy_descriptors(self, feature_store_path):
        """测试存储 numpy 描述符"""
        store = FeatureStore(feature_store_path)
        
        # 存储不同类型的 numpy 数组
        features = {
            "uint8": np.ones((10, 32), dtype=np.uint8),
            "float32": np.ones((10, 32), dtype=np.float32),
            "int32": np.ones((10, 32), dtype=np.int32),
        }
        
        store.save_features(features)
        loaded = store.load_features()
        
        for key in features:
            assert key in loaded, f"应保存 {key} 特征"


class TestFeatureStoreEdgeCases:
    """边界情况测试"""
    
    @pytest.mark.unit
    def test_path_with_spaces(self, temp_dir):
        """测试包含空格的路径"""
        space_dir = os.path.join(temp_dir, "path with spaces")
        os.makedirs(space_dir, exist_ok=True)
        
        store_path = os.path.join(space_dir, "features.pkl")
        store = FeatureStore(store_path)
        
        features = {"img.jpg": np.ones((5, 32), dtype=np.uint8)}
        store.save_features(features)
        
        loaded = store.load_features()
        assert "img.jpg" in loaded
    
    @pytest.mark.unit
    def test_unicode_paths(self, temp_dir):
        """测试 Unicode 路径"""
        unicode_dir = os.path.join(temp_dir, "目录名称")
        os.makedirs(unicode_dir, exist_ok=True)
        
        store_path = os.path.join(unicode_dir, "features.pkl")
        store = FeatureStore(store_path)
        
        features = {"图片.jpg": np.ones((5, 32), dtype=np.uint8)}
        store.save_features(features)
        
        loaded = store.load_features()
        assert "图片.jpg" in loaded
    
    @pytest.mark.unit
    def test_very_long_path(self, temp_dir):
        """测试很长的路径（Windows 限制测试）"""
        long_dir = temp_dir
        for i in range(5):
            long_dir = os.path.join(long_dir, f"dir_{i}" * 5)
        
        os.makedirs(long_dir, exist_ok=True)
        store_path = os.path.join(long_dir, "features.pkl")
        
        store = FeatureStore(store_path)
        features = {"img.jpg": np.ones((5, 32), dtype=np.uint8)}
        
        try:
            store.save_features(features)
            loaded = store.load_features()
            assert "img.jpg" in loaded
        except (OSError, ValueError):
            # Windows 路径长度限制可能导致异常
            pytest.skip("路径过长（Windows 限制）")

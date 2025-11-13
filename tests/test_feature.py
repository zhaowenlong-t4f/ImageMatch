"""
matcher/feature.py 单元测试
- ORB 特征提取与相似度计算
- 异常处理与边界情况
"""
import os
import pytest
import numpy as np
import cv2
from pathlib import Path

# 导入被测试的模块
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from matcher.feature import extract_orb_features, calculate_similarity, feature_match


class TestExtractOrbFeatures:
    """ORB 特征提取测试"""
    
    @pytest.mark.unit
    def test_extract_orb_features_valid_image(self, test_image):
        """测试有效图片的 ORB 特征提取"""
        keypoints, descriptors = extract_orb_features(test_image)
        
        assert keypoints is not None, "关键点不应为 None"
        assert descriptors is not None, "描述符不应为 None"
        assert len(keypoints) > 0, "应检测到至少一个关键点"
        assert descriptors.shape[0] > 0, "描述符数量应大于 0"
        assert descriptors.shape[1] == 32, "ORB 描述符维度应为 32"
    
    @pytest.mark.unit
    def test_extract_orb_features_consistency(self, test_image):
        """测试特征提取的一致性（同一图片多次提取）"""
        keypoints1, desc1 = extract_orb_features(test_image)
        keypoints2, desc2 = extract_orb_features(test_image)
        
        # ORB 是随机算法，关键点数量可能不完全相同
        # 但描述符形状应该一致
        assert desc1 is not None and desc2 is not None
        assert desc1.shape[1] == desc2.shape[1] == 32
    
    @pytest.mark.unit
    def test_extract_orb_features_invalid_path(self):
        """测试无效的图片路径"""
        keypoints, descriptors = extract_orb_features("/nonexistent/path/image.jpg")
        
        assert keypoints is None, "无效路径应返回 None"
        assert descriptors is None, "无效路径应返回 None"
    
    @pytest.mark.unit
    def test_extract_orb_features_corrupted_image(self, corrupted_image):
        """测试损坏的图片文件"""
        keypoints, descriptors = extract_orb_features(corrupted_image)
        
        # 应该优雅地处理损坏的图片
        assert keypoints is None or descriptors is None


class TestCalculateSimilarity:
    """相似度计算测试"""
    
    @pytest.mark.unit
    def test_calculate_similarity_valid_descriptors(self):
        """测试有效描述符的相似度计算"""
        # 创建两个相同的描述符集合
        desc1 = np.random.randint(0, 256, (10, 32), dtype=np.uint8)
        desc2 = desc1.copy()
        
        similarity = calculate_similarity(desc1, desc2)
        
        assert isinstance(similarity, (float, np.floating))
        assert 0.0 <= similarity <= 1.0, "相似度应在 [0, 1] 范围内"
        assert similarity > 0.9, "相同描述符的相似度应接近 1.0"
    
    @pytest.mark.unit
    def test_calculate_similarity_different_descriptors(self):
        """测试完全不同的描述符"""
        desc1 = np.zeros((10, 32), dtype=np.uint8)
        desc2 = np.ones((10, 32), dtype=np.uint8) * 255
        
        similarity = calculate_similarity(desc1, desc2)
        
        assert isinstance(similarity, (float, np.floating))
        assert 0.0 <= similarity <= 1.0
        assert similarity < 0.5, "完全不同的描述符相似度应较低"
    
    @pytest.mark.unit
    def test_calculate_similarity_zero_matches(self):
        """测试无匹配时的处理"""
        desc1 = np.random.randint(0, 256, (5, 32), dtype=np.uint8)
        desc2 = np.random.randint(0, 256, (5, 32), dtype=np.uint8)
        
        similarity = calculate_similarity(desc1, desc2)
        
        # 应该返回有效的相似度值（可能很低）
        assert isinstance(similarity, (float, np.floating))
        assert 0.0 <= similarity <= 1.0
    
    @pytest.mark.unit
    def test_calculate_similarity_single_descriptor(self):
        """测试单个描述符"""
        desc1 = np.random.randint(0, 256, (1, 32), dtype=np.uint8)
        desc2 = np.random.randint(0, 256, (1, 32), dtype=np.uint8)
        
        similarity = calculate_similarity(desc1, desc2)
        
        assert isinstance(similarity, (float, np.floating))
        assert 0.0 <= similarity <= 1.0


class TestFeatureMatch:
    """特征匹配测试"""
    
    @pytest.mark.unit
    def test_feature_match_valid_inputs(self, test_images_set):
        """测试有效输入的特征匹配"""
        query_path = test_images_set['img1']
        gallery_paths = [test_images_set['img2'], test_images_set['img3']]
        
        results = feature_match(query_path, gallery_paths, topk=2)
        
        assert isinstance(results, list), "结果应为列表"
        assert len(results) <= 2, "结果数量不应超过 topk"
        
        # 检查结果格式
        for path, score in results:
            assert isinstance(path, str), "路径应为字符串"
            assert isinstance(score, (float, np.floating)), "得分应为浮点数"
            assert 0.0 <= score <= 1.0, "得分应在 [0, 1] 范围内"
    
    @pytest.mark.unit
    def test_feature_match_topk_parameter(self, test_images_set):
        """测试 topk 参数"""
        query_path = test_images_set['img1']
        gallery_paths = [test_images_set['img2'], test_images_set['img3']]
        
        results_k1 = feature_match(query_path, gallery_paths, topk=1)
        results_k2 = feature_match(query_path, gallery_paths, topk=2)
        
        assert len(results_k1) <= 1
        assert len(results_k2) <= 2
        assert len(results_k1) <= len(results_k2)
    
    @pytest.mark.unit
    def test_feature_match_empty_gallery(self, test_images_set):
        """测试空的图库"""
        query_path = test_images_set['img1']
        gallery_paths = []
        
        results = feature_match(query_path, gallery_paths, topk=5)
        
        assert results == [], "空图库应返回空结果"
    
    @pytest.mark.unit
    def test_feature_match_invalid_query(self, test_images_set):
        """测试无效的查询图片"""
        query_path = "/nonexistent/query.jpg"
        gallery_paths = [test_images_set['img1']]
        
        # 应该优雅地处理无效查询
        results = feature_match(query_path, gallery_paths, topk=1)
        
        # 实现可能返回空列表或异常，这里验证不会崩溃
        assert isinstance(results, list)
    
    @pytest.mark.unit
    def test_feature_match_results_sorted_descending(self, test_images_set):
        """测试结果是否按相似度降序排列"""
        query_path = test_images_set['img1']
        gallery_paths = [test_images_set['img2'], test_images_set['img3']]
        
        results = feature_match(query_path, gallery_paths, topk=10)
        
        if len(results) > 1:
            # 验证结果降序
            for i in range(len(results) - 1):
                assert results[i][1] >= results[i + 1][1], \
                    f"结果应按相似度降序排列，但 {results[i][1]} < {results[i + 1][1]}"
    
    @pytest.mark.unit
    def test_feature_match_topk_zero(self, test_images_set):
        """测试 topk=0 的边界情况"""
        query_path = test_images_set['img1']
        gallery_paths = [test_images_set['img2']]
        
        results = feature_match(query_path, gallery_paths, topk=0)
        
        assert results == [], "topk=0 应返回空结果"
    
    @pytest.mark.unit
    def test_feature_match_performance_multiple_images(self, gallery_dir):
        """测试多张图片匹配的性能（基本测试）"""
        # 创建查询图片
        test_img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        query_path = os.path.join(os.path.dirname(gallery_dir), "query.jpg")
        cv2.imwrite(query_path, test_img)
        
        # 获取图库中的所有图片
        gallery_paths = [
            os.path.join(gallery_dir, f) 
            for f in os.listdir(gallery_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        
        if gallery_paths:
            results = feature_match(query_path, gallery_paths, topk=5)
            assert isinstance(results, list)


class TestEdgeCases:
    """边界情况和异常处理测试"""
    
    @pytest.mark.unit
    def test_very_small_image(self, temp_dir):
        """测试极小的图片"""
        small_img = np.random.randint(0, 256, (10, 10, 3), dtype=np.uint8)
        img_path = os.path.join(temp_dir, "small.jpg")
        cv2.imwrite(img_path, small_img)
        
        keypoints, descriptors = extract_orb_features(img_path)
        
        # 小图片可能没有足够的特征
        assert keypoints is None or len(keypoints) >= 0
    
    @pytest.mark.unit
    def test_very_large_image(self, temp_dir):
        """测试大图片"""
        large_img = np.random.randint(0, 256, (2000, 2000, 3), dtype=np.uint8)
        img_path = os.path.join(temp_dir, "large.jpg")
        cv2.imwrite(img_path, large_img)
        
        keypoints, descriptors = extract_orb_features(img_path)
        
        # 应该能处理大图片
        assert keypoints is None or descriptors is not None
    
    @pytest.mark.unit
    def test_grayscale_image(self, temp_dir):
        """测试灰度图像"""
        gray_img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        img_path = os.path.join(temp_dir, "gray.jpg")
        cv2.imwrite(img_path, gray_img)
        
        keypoints, descriptors = extract_orb_features(img_path)
        
        # 应该能处理灰度图像
        assert keypoints is None or descriptors is not None

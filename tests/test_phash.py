"""
matcher/phash.py 单元测试 - 感知哈希算法
"""
import os
import pytest
import numpy as np
import cv2

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from matcher.phash import phash, hamming_distance, phash_match


class TestPhash:
    """感知哈希计算测试"""
    
    @pytest.mark.unit
    def test_phash_valid_image(self, test_image):
        """测试有效图片的哈希计算"""
        ph = phash(test_image)
        
        assert ph is not None
        assert isinstance(ph, np.ndarray)
        assert ph.shape == (64,)
    
    @pytest.mark.unit
    def test_phash_consistency(self, test_image):
        """测试同一图片的哈希一致性"""
        ph1 = phash(test_image)
        ph2 = phash(test_image)
        
        assert np.array_equal(ph1, ph2)
    
    @pytest.mark.unit
    def test_phash_invalid_path(self):
        """测试无效路径"""
        try:
            ph = phash("/nonexistent/image.jpg")
        except (FileNotFoundError, OSError):
            pass
    
    @pytest.mark.unit
    def test_phash_different_sizes(self, temp_dir):
        """测试不同尺寸的图片生成相同维度的哈希"""
        sizes = [(50, 50), (100, 100), (200, 200)]
        
        for i, size in enumerate(sizes):
            img = np.random.randint(0, 256, (*size, 3), dtype=np.uint8)
            img_path = os.path.join(temp_dir, f"img_{i}.jpg")
            cv2.imwrite(img_path, img)
            
            ph = phash(img_path)
            assert ph is not None
            assert ph.shape == (64,)


class TestHammingDistance:
    """汉明距离计算测试"""
    
    @pytest.mark.unit
    def test_hamming_distance_identical(self):
        """测试完全相同的哈希"""
        h1 = np.ones(64, dtype=int)
        h2 = np.ones(64, dtype=int)
        
        dist = hamming_distance(h1, h2)
        assert dist == 0
    
    @pytest.mark.unit
    def test_hamming_distance_completely_different(self):
        """测试完全不同的哈希"""
        h1 = np.zeros(64, dtype=int)
        h2 = np.ones(64, dtype=int)
        
        dist = hamming_distance(h1, h2)
        assert dist == 64
    
    @pytest.mark.unit
    def test_hamming_distance_half(self):
        """测试半数不同"""
        h1 = np.concatenate([np.zeros(32, dtype=int), np.ones(32, dtype=int)])
        h2 = np.ones(64, dtype=int)
        
        dist = hamming_distance(h1, h2)
        assert dist == 32
    
    @pytest.mark.unit
    def test_hamming_distance_symmetry(self):
        """测试汉明距离的对称性"""
        h1 = np.random.randint(0, 2, 64)
        h2 = np.random.randint(0, 2, 64)
        
        d1 = hamming_distance(h1, h2)
        d2 = hamming_distance(h2, h1)
        
        assert d1 == d2
    
    @pytest.mark.unit
    def test_hamming_distance_range(self):
        """测试汉明距离的范围"""
        h1 = np.random.randint(0, 2, 64)
        h2 = np.random.randint(0, 2, 64)
        
        dist = hamming_distance(h1, h2)
        assert 0 <= dist <= 64


class TestPhashMatch:
    """基于 phash 的匹配测试"""
    
    @pytest.mark.unit
    def test_phash_match_valid_inputs(self, test_images_set):
        """测试有效输入的匹配"""
        query_path = test_images_set['img1']
        gallery_paths = [test_images_set['img2'], test_images_set['img3']]
        
        results = phash_match(query_path, gallery_paths, topk=2)
        
        assert isinstance(results, list)
        assert len(results) <= 2
        
        for path, score in results:
            assert isinstance(path, str)
            assert 0.0 <= score <= 1.0
    
    @pytest.mark.unit
    def test_phash_match_topk(self, test_images_set):
        """测试 topk 参数"""
        query_path = test_images_set['img1']
        gallery_paths = [test_images_set['img2'], test_images_set['img3']]
        
        r1 = phash_match(query_path, gallery_paths, topk=1)
        r2 = phash_match(query_path, gallery_paths, topk=2)
        
        assert len(r1) <= 1
        assert len(r2) <= 2
    
    @pytest.mark.unit
    def test_phash_match_empty_gallery(self, test_images_set):
        """测试空图库"""
        query_path = test_images_set['img1']
        
        results = phash_match(query_path, [], topk=5)
        assert results == []
    
    @pytest.mark.unit
    def test_phash_match_sorted(self, test_images_set):
        """测试结果按相似度降序排列"""
        query_path = test_images_set['img1']
        gallery_paths = [test_images_set['img2'], test_images_set['img3']]
        
        results = phash_match(query_path, gallery_paths, topk=10)
        
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i][1] >= results[i + 1][1]

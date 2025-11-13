"""
pytest 配置与共享 fixture
"""
import os
import tempfile
from pathlib import Path
import shutil
import numpy as np
import cv2
from PIL import Image
import pytest


@pytest.fixture
def temp_dir():
    """创建临时目录"""
    tmp_dir = tempfile.mkdtemp()
    yield tmp_dir
    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture
def test_image(temp_dir):
    """创建测试用图片（100x100 的彩色随机图片）"""
    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    img_path = os.path.join(temp_dir, "test.jpg")
    cv2.imwrite(img_path, img)
    return img_path


@pytest.fixture
def test_images_set(temp_dir):
    """创建多张测试用图片集合"""
    images = {}
    
    # 图片1：随机内容
    img1 = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    path1 = os.path.join(temp_dir, "img1.jpg")
    cv2.imwrite(path1, img1)
    images['img1'] = path1
    
    # 图片2：相似内容（基于图片1的变体）
    img2 = cv2.GaussianBlur(img1, (5, 5), 0)
    path2 = os.path.join(temp_dir, "img2.jpg")
    cv2.imwrite(path2, img2)
    images['img2'] = path2
    
    # 图片3：完全不同的内容
    img3 = np.zeros((100, 100, 3), dtype=np.uint8)
    img3[:50, :] = 255  # 上半部分白色
    path3 = os.path.join(temp_dir, "img3.jpg")
    cv2.imwrite(path3, img3)
    images['img3'] = path3
    
    return images


@pytest.fixture
def corrupted_image(temp_dir):
    """创建损坏的图片文件"""
    img_path = os.path.join(temp_dir, "corrupted.jpg")
    with open(img_path, 'wb') as f:
        f.write(b'\xFF\xD8\xFF\xE0' + b'invalid_data' * 100)
    return img_path


@pytest.fixture
def gallery_dir(test_images_set, temp_dir):
    """创建模拟的图库目录"""
    gallery = os.path.join(temp_dir, "gallery")
    os.makedirs(gallery, exist_ok=True)
    
    # 复制测试图片到图库
    for name, src_path in test_images_set.items():
        dst_path = os.path.join(gallery, f"{name}.jpg")
        shutil.copy(src_path, dst_path)
    
    return gallery


@pytest.fixture
def feature_store_path(temp_dir):
    """特征存储文件路径"""
    return os.path.join(temp_dir, "features.pkl")


@pytest.fixture
def mock_config(temp_dir, gallery_dir, feature_store_path):
    """创建模拟配置字典"""
    # 确保 feature_store_path 目录存在
    os.makedirs(os.path.dirname(feature_store_path), exist_ok=True)
    return {
        'svn_url': 'https://example.com/repo',
        'gallery_path': gallery_dir,
        'feature_store_path': feature_store_path,
    }

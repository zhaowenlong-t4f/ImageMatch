"""
ImageMatch 功能测试脚本
测试特征提取、特征持久化、图片匹配等核心功能
"""

import os
import sys
import tempfile
import shutil
from PIL import Image
import numpy as np

def create_test_image(path, size=(100, 100), color_pattern='random'):
    """创建测试图片"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if color_pattern == 'random':
        img_array = np.random.randint(0, 256, (size[0], size[1], 3), dtype=np.uint8)
    elif color_pattern == 'gray':
        img_array = np.full((size[0], size[1], 3), 128, dtype=np.uint8)
    else:
        img_array = np.ones((size[0], size[1], 3), dtype=np.uint8) * 200
    img = Image.fromarray(img_array, 'RGB')
    img.save(path)
    return path

def test_feature_extraction():
    """测试特征提取"""
    print("=" * 50)
    print("测试 1: 特征提取")
    print("=" * 50)
    try:
        from matcher.feature import extract_orb_features
        test_img = create_test_image('/tmp/test_extract.jpg')
        kp, des = extract_orb_features(test_img)
        if kp is not None and des is not None:
            print(f"✓ 特征提取成功: {len(kp)} 个关键点")
            return True
        else:
            print("✗ 特征提取失败: 特征为空")
            return False
    except Exception as e:
        print(f"✗ 特征提取异常: {e}")
        return False

def test_feature_store():
    """测试特征持久化"""
    print("\n" + "=" * 50)
    print("测试 2: 特征持久化")
    print("=" * 50)
    try:
        from feature_store.feature_store import FeatureStore
        from matcher.feature import extract_orb_features
        
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = os.path.join(tmpdir, 'features.pkl')
            store = FeatureStore(store_path)
            
            # 创建测试数据
            test_features = {
                'img1.jpg': extract_orb_features(create_test_image(os.path.join(tmpdir, 'img1.jpg'))),
                'img2.jpg': extract_orb_features(create_test_image(os.path.join(tmpdir, 'img2.jpg')))
            }
            
            # 保存
            store.save(test_features)
            if not os.path.exists(store_path):
                print("✗ 特征保存失败")
                return False
            
            # 加载
            loaded = store.load()
            if len(loaded) == 2:
                print(f"✓ 特征持久化成功: {len(loaded)} 个特征已保存并加载")
                return True
            else:
                print("✗ 特征加载失败")
                return False
    except Exception as e:
        print(f"✗ 特征持久化异常: {e}")
        return False

def test_similarity_match():
    """测试相似度匹配"""
    print("\n" + "=" * 50)
    print("测试 3: 相似度匹配")
    print("=" * 50)
    try:
        from matcher.feature import feature_match
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # 创建多个测试图片
            query_img = create_test_image(os.path.join(tmpdir, 'query.jpg'), color_pattern='gray')
            gallery_imgs = [
                create_test_image(os.path.join(tmpdir, f'gallery_{i}.jpg'), color_pattern='random')
                for i in range(5)
            ]
            
            results = feature_match(query_img, gallery_imgs, topk=3)
            if len(results) > 0 and len(results[0]) == 2:
                print(f"✓ 相似度匹配成功: 返回 {len(results)} 张匹配图片")
                for i, (path, score) in enumerate(results, 1):
                    print(f"  {i}. {os.path.basename(path)}: 相似度 {score:.4f}")
                return True
            else:
                print("✗ 相似度匹配返回结果格式错误")
                return False
    except Exception as e:
        print(f"✗ 相似度匹配异常: {e}")
        return False

def test_svn_sync():
    """测试SVN同步（仅检查类是否能实例化）"""
    print("\n" + "=" * 50)
    print("测试 4: SVN同步模块")
    print("=" * 50)
    try:
        from svn_sync.svn_sync import SvnSync
        
        svn = SvnSync('http://example.com/repo', './test_gallery/')
        if svn.repo_url and svn.local_path:
            print("✓ SVN同步模块初始化成功")
            return True
        else:
            print("✗ SVN同步模块初始化失败")
            return False
    except Exception as e:
        print(f"✗ SVN同步模块异常: {e}")
        return False

def main():
    print("\n" + "=" * 50)
    print("ImageMatch 功能测试")
    print("=" * 50)
    
    results = []
    results.append(("特征提取", test_feature_extraction()))
    results.append(("特征持久化", test_feature_store()))
    results.append(("相似度匹配", test_similarity_match()))
    results.append(("SVN同步", test_svn_sync()))
    
    print("\n" + "=" * 50)
    print("测试总结")
    print("=" * 50)
    passed = sum(1 for _, result in results if result)
    total = len(results)
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name}: {status}")
    print(f"\n总体: {passed}/{total} 项测试通过")
    
    return passed == total

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

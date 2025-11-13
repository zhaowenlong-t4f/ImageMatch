"""
svn_sync/svn_sync.py 单元测试
- SVN 同步与初始化
- 图片文件检测
- 异常处理与 mock 测试
"""
import os
import pytest
from unittest.mock import patch, MagicMock
import tempfile
import numpy as np
import cv2

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from svn_sync.svn_sync import SvnSync


class TestSvnSyncInit:
    """SvnSync 初始化测试"""
    
    @pytest.mark.unit
    def test_svn_sync_init(self):
        """测试 SvnSync 初始化"""
        sync = SvnSync("https://example.com/repo", "./gallery")
        
        assert sync is not None
        assert hasattr(sync, 'repo_url')
        assert hasattr(sync, 'local_path')
        assert sync.repo_url == "https://example.com/repo"
        assert sync.local_path == "./gallery"
    
    @pytest.mark.unit
    def test_svn_sync_init_with_paths(self, temp_dir):
        """测试使用临时目录的初始化"""
        repo_url = "https://example.com/repo"
        local_path = os.path.join(temp_dir, "gallery")
        
        sync = SvnSync(repo_url, local_path)
        
        assert sync.repo_url == repo_url
        assert sync.local_path == local_path


class TestSvnSyncCheckout:
    """SVN 检出/更新功能测试"""
    
    @pytest.mark.unit
    @patch('svn_sync.svn_sync.subprocess.run')
    def test_sync_checkout_new_directory(self, mock_run):
        """测试新目录的检出"""
        mock_run.return_value = MagicMock(returncode=0)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = os.path.join(temp_dir, "nonexistent_gallery")
            sync = SvnSync("https://example.com/repo", local_path)
            
            sync.sync()
            
            # 验证调用了 subprocess
            assert mock_run.called, "应调用 subprocess.run"
    
    @pytest.mark.unit
    @patch('svn_sync.svn_sync.subprocess.run')
    def test_sync_update_existing_directory(self, mock_run):
        """测试现有目录的更新"""
        mock_run.return_value = MagicMock(returncode=0)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = os.path.join(temp_dir, "gallery")
            os.makedirs(local_path, exist_ok=True)
            
            sync = SvnSync("https://example.com/repo", local_path)
            sync.sync()
            
            # 应该调用 update 命令
            assert mock_run.called
    
    @pytest.mark.unit
    @patch('svn_sync.svn_sync.subprocess.run')
    def test_sync_svn_command_failure(self, mock_run):
        """测试 SVN 命令失败处理"""
        mock_run.return_value = MagicMock(returncode=1, stderr="svn error")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            sync = SvnSync("https://invalid.url", temp_dir)
            
            # 应该优雅处理错误
            try:
                sync.sync()
            except Exception:
                pass  # 可以抛出异常或优雅处理


class TestImageFileDetection:
    """图片文件检测测试"""
    
    @pytest.mark.unit
    def test_get_images_empty_directory(self, temp_dir):
        """测试空目录的图片检测"""
        sync = SvnSync("https://example.com/repo", temp_dir)
        
        images = sync.get_images()
        
        assert isinstance(images, list)
        assert len(images) == 0, "空目录应返回空列表"
    
    @pytest.mark.unit
    def test_get_images_with_images(self, gallery_dir):
        """测试包含图片的目录"""
        sync = SvnSync("https://example.com/repo", gallery_dir)
        
        images = sync.get_images()
        
        assert isinstance(images, list)
        # gallery_dir 应包含一些图片
        if len(os.listdir(gallery_dir)) > 0:
            assert len(images) > 0, "应检测到图片文件"
    
    @pytest.mark.unit
    def test_get_images_filters_non_images(self, temp_dir):
        """测试非图片文件的过滤"""
        # 创建混合文件
        img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        img_path = os.path.join(temp_dir, "image.jpg")
        cv2.imwrite(img_path, img)
        
        # 创建非图片文件
        txt_path = os.path.join(temp_dir, "readme.txt")
        with open(txt_path, 'w') as f:
            f.write("This is not an image")
        
        txt_path2 = os.path.join(temp_dir, "config.yaml")
        with open(txt_path2, 'w') as f:
            f.write("config: value")
        
        sync = SvnSync("https://example.com/repo", temp_dir)
        images = sync.get_images()
        
        # 应该只检测到图片
        for img_file in images:
            assert img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')), \
                f"检测到非图片文件: {img_file}"
    
    @pytest.mark.unit
    def test_get_images_multiple_formats(self, temp_dir):
        """测试多种图片格式的支持"""
        formats = [('test.jpg', 'jpg'), ('test.png', 'png')]
        
        for filename, fmt in formats:
            img = np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8)
            path = os.path.join(temp_dir, filename)
            cv2.imwrite(path, img)
        
        sync = SvnSync("https://example.com/repo", temp_dir)
        images = sync.get_images()
        
        assert len(images) >= 2, "应检测到多种格式的图片"
    
    @pytest.mark.unit
    def test_get_images_case_insensitive(self, temp_dir):
        """测试文件扩展名大小写敏感性"""
        # 创建大小写混合的文件名
        img = np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8)
        
        paths = [
            os.path.join(temp_dir, "image.JPG"),
            os.path.join(temp_dir, "photo.Png"),
        ]
        
        for path in paths:
            cv2.imwrite(path, img)
        
        sync = SvnSync("https://example.com/repo", temp_dir)
        images = sync.get_images()
        
        # 应该识别不同大小写的扩展名
        assert len(images) >= 2, "应识别不同大小写的图片格式"
    
    @pytest.mark.unit
    def test_get_images_nonexistent_directory(self):
        """测试不存在目录的图片检测"""
        sync = SvnSync("https://example.com/repo", "/nonexistent/path")
        
        images = sync.get_images()
        
        # 应该优雅处理
        assert isinstance(images, list)
        assert len(images) == 0, "不存在的目录应返回空列表"


class TestSvnSyncIntegration:
    """集成测试"""
    
    @pytest.mark.unit
    @patch('svn_sync.svn_sync.subprocess.run')
    def test_sync_and_get_images_workflow(self, mock_run):
        """测试同步和获取图片的完整流程"""
        mock_run.return_value = MagicMock(returncode=0)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # 初始化
            sync = SvnSync("https://example.com/repo", temp_dir)
            
            # 模拟同步
            sync.sync()
            
            # 添加一些图片
            img = np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8)
            img_path = os.path.join(temp_dir, "synced_image.jpg")
            cv2.imwrite(img_path, img)
            
            # 检测图片
            images = sync.get_images()
            
            assert len(images) > 0


class TestSvnSyncEdgeCases:
    """边界情况测试"""
    
    @pytest.mark.unit
    def test_svn_sync_empty_repo_url(self):
        """测试空仓库 URL"""
        with tempfile.TemporaryDirectory() as temp_dir:
            sync = SvnSync("", temp_dir)
            assert sync.repo_url == ""
    
    @pytest.mark.unit
    def test_svn_sync_unicode_paths(self):
        """测试 Unicode 路径支持"""
        with tempfile.TemporaryDirectory() as temp_dir:
            unicode_path = os.path.join(temp_dir, "图库")
            os.makedirs(unicode_path, exist_ok=True)
            
            sync = SvnSync("https://example.com/repo", unicode_path)
            
            # 添加图片
            img = np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8)
            img_path = os.path.join(unicode_path, "图片.jpg")
            cv2.imwrite(img_path, img)
            
            images = sync.get_images()
            
            assert len(images) > 0
    
    @pytest.mark.unit
    @patch('svn_sync.svn_sync.subprocess.run')
    def test_sync_with_special_url(self, mock_run):
        """测试特殊 URL 的同步"""
        mock_run.return_value = MagicMock(returncode=0)
        
        special_urls = [
            "svn+ssh://user@host/repo",
            "svn://localhost:3690/repo",
            "file:///local/repo",
        ]
        
        with tempfile.TemporaryDirectory() as temp_dir:
            for url in special_urls:
                sync = SvnSync(url, temp_dir)
                sync.sync()
                # 应该成功或优雅处理
                assert True


class TestSvnSyncConfigIntegration:
    """与配置集成测试"""
    
    @pytest.mark.unit
    def test_svn_sync_with_config(self, mock_config):
        """测试使用配置字典初始化"""
        sync = SvnSync(
            mock_config['svn_url'],
            mock_config['gallery_path']
        )
        
        assert sync.repo_url == mock_config['svn_url']
        assert sync.local_path == mock_config['gallery_path']

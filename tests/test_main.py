"""
main.py integration tests
"""
import os
import pytest
import yaml
import tempfile
from unittest.mock import patch, MagicMock
import numpy as np
import cv2

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import load_config, load_gallery


class TestConfigLoading:
    """Configuration loading tests"""
    
    @pytest.mark.unit
    def test_load_config_valid(self, temp_dir):
        """Test loading valid config"""
        config_path = os.path.join(temp_dir, "config.yaml")
        config_data = {
            'svn_url': 'https://example.com/repo',
            'gallery_path': './gallery',
            'feature_store_path': './feature_store/features.pkl'
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)
        
        loaded_config = load_config(config_path)
        
        assert loaded_config is not None
        assert loaded_config['svn_url'] == config_data['svn_url']
    
    @pytest.mark.unit
    def test_load_config_nonexistent(self):
        """Test loading nonexistent config"""
        nonexistent_path = "/nonexistent/config.yaml"
        
        try:
            config = load_config(nonexistent_path)
            assert config is None or config == {}
        except FileNotFoundError:
            pass


class TestGalleryLoading:
    """Gallery loading tests"""
    
    @pytest.mark.unit
    def test_load_gallery_empty(self, temp_dir):
        """Test loading empty gallery"""
        gallery_path = os.path.join(temp_dir, "empty_gallery")
        os.makedirs(gallery_path, exist_ok=True)
        
        images = load_gallery(gallery_path)
        
        assert isinstance(images, list)
        assert len(images) == 0
    
    @pytest.mark.unit
    def test_load_gallery_with_images(self, gallery_dir):
        """Test loading gallery with images"""
        images = load_gallery(gallery_dir)
        
        assert isinstance(images, list)
        if len(os.listdir(gallery_dir)) > 0:
            assert len(images) > 0
    
    @pytest.mark.unit
    def test_load_gallery_nonexistent(self):
        """Test loading nonexistent directory"""
        nonexistent = "/nonexistent/gallery"
        
        images = load_gallery(nonexistent)
        
        assert isinstance(images, list)
        assert len(images) == 0


class TestIntegration:
    """Integration tests"""
    
    @pytest.mark.integration
    def test_rebuild_features_workflow(self, gallery_dir, feature_store_path):
        """Test complete rebuild workflow"""
        from feature_store.feature_store import FeatureStore
        from matcher.feature import extract_orb_features
        
        if len(os.listdir(gallery_dir)) == 0:
            img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(gallery_dir, "test.jpg"), img)
        
        store = FeatureStore(feature_store_path)
        store.rebuild_all(gallery_dir, extract_orb_features)
        
        assert os.path.exists(feature_store_path)
        
        loaded = store.load()
        assert len(loaded) > 0

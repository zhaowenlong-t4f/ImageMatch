#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
from matcher.feature import _read_image_with_chinese_path

test_path = './test.png'
blood02_path = './gallery/C-叉鱼切图/UI_FishingGame_Blood_02.png'

img1 = _read_image_with_chinese_path(test_path)
img2 = _read_image_with_chinese_path(blood02_path)

print(f"test.png shape: {img1.shape}, dtype: {img1.dtype}")
print(f"test.png unique colors (RGB channels):")
print(f"  R: {np.unique(img1[:,:,2])}")
print(f"  G: {np.unique(img1[:,:,1])}")
print(f"  B: {np.unique(img1[:,:,0])}")

print(f"\nBlood_02.png shape: {img2.shape}, dtype: {img2.dtype}")
print(f"Blood_02.png unique colors (RGB channels):")
print(f"  R: {np.unique(img2[:,:,2])}")
print(f"  G: {np.unique(img2[:,:,1])}")
print(f"  B: {np.unique(img2[:,:,0])}")

# Check if they have alpha channel
if img1.shape[2] == 4:
    print(f"\ntest.png has alpha channel")
    print(f"  Non-transparent pixels: {np.count_nonzero(img1[:,:,3])}")
    
if img2.shape[2] == 4:
    print(f"Blood_02.png has alpha channel")
    print(f"  Non-transparent pixels: {np.count_nonzero(img2[:,:,3])}")

# Check shape similarity
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# Simple shape comparison: binarize and check
_, bin1 = cv2.threshold(gray1, 1, 255, cv2.THRESH_BINARY)
_, bin2 = cv2.threshold(gray2, 1, 255, cv2.THRESH_BINARY)

print(f"\nBinary match (after threshold): {np.sum(bin1 == bin2)} / {bin1.size} pixels match")
print(f"Shape similarity: {np.sum(bin1 == bin2) / bin1.size * 100:.2f}%")

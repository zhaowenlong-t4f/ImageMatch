#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from matcher.feature import extract_orb_features, calculate_similarity

test_path = './test.png'
blood02_path = './gallery/C-叉鱼切图/UI_FishingGame_Blood_02.png'

feat1 = extract_orb_features(test_path)
feat2 = extract_orb_features(blood02_path)

if feat1 is not None and feat2 is not None:
    sim = calculate_similarity(feat1, feat2)
    print(f'test.png vs Blood_02.png: {sim:.4f} ({sim*100:.2f}%)')
else:
    print('Failed to extract features')

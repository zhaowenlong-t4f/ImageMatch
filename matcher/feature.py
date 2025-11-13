import cv2
import numpy as np
from scipy import stats

def _keypoint_to_tuple(kp):
    """将cv2.KeyPoint对象转换为可序列化的元组"""
    return (kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response, kp.octave, kp.class_id)

def _tuple_to_keypoint(t):
    """将元组转换回cv2.KeyPoint对象"""
    return cv2.KeyPoint(t[0], t[1], t[2], t[3], t[4], t[5], t[6])

def _extract_grayscale_features(img_path):
    """
    提取图像特征，基于结构和对比度而不是绝对灰度值
    这样可以忽略整体亮度差异，专注于图像结构
    """
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    
    # 转换到 HSV 色彩空间
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v_channel = img_hsv[:, :, 2]  # 亮度
    
    # 对V通道进行直方图均衡化，消除亮度差异
    v_equalized = cv2.equalizeHist(v_channel)
    
    # 计算梯度（对比度），而不是绝对值
    sobelx = cv2.Sobel(v_equalized, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(v_equalized, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(sobelx**2 + sobely**2)
    
    features = []
    
    # 1. 均衡化后的V通道直方图（消除亮度差异）
    v_hist = cv2.calcHist([v_equalized], [0], None, [256], [0, 256])
    v_hist = v_hist.flatten() / np.sum(v_hist)
    features.append(v_hist * 0.35)  # 权重 35%
    
    # 2. 梯度直方图（结构/对比度信息）
    gradient_norm = np.uint8(np.clip(gradient / (np.max(gradient) + 1e-6) * 255, 0, 255))
    gradient_hist = cv2.calcHist([gradient_norm], [0], None, [256], [0, 256])
    gradient_hist = gradient_hist.flatten() / np.sum(gradient_hist)
    features.append(gradient_hist * 0.30)  # 权重 30%
    
    # 3. 边缘检测（Canny）
    edges = cv2.Canny(v_equalized, 50, 150)
    edge_hist = cv2.calcHist([edges], [0], None, [2], [0, 256])
    edge_hist = edge_hist.flatten() / np.sum(edge_hist)
    features.append(np.pad(edge_hist, (0, 254), 'constant') * 0.15)  # 权重 15%
    
    # 4. 分块梯度特征（8x8 网格，基于结构）
    h, w = gradient.shape
    block_h, block_w = h // 8, w // 8
    block_features = []
    for i in range(8):
        for j in range(8):
            grad_block = gradient[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w]
            grad_mean = np.mean(grad_block) / (np.max(gradient) + 1e-6)
            grad_std = np.std(grad_block) / (np.max(gradient) + 1e-6)
            block_features.extend([grad_mean, grad_std])
    block_features = np.array(block_features)
    features.append(block_features * 0.15)  # 权重 15%
    
    # 5. 全局梯度统计
    grad_mean = np.mean(gradient) / (np.max(gradient) + 1e-6)
    grad_std = np.std(gradient) / (np.max(gradient) + 1e-6)
    features.append(np.array([grad_mean, grad_std, 0, 0]) * 0.05)  # 权重 5%
    
    # 组合所有特征
    combined_features = np.concatenate(features)
    combined_features = np.clip(combined_features, 0, 1)
    return combined_features.astype(np.float32)

def extract_orb_features(img_path):
    """
    提取灰度图特征用于相似度计算
    返回：(keypoints_list, descriptors_float32)
    """
    features = _extract_grayscale_features(img_path)
    if features is None:
        return None, None
    
    # 为了兼容 feature_store，返回 (keypoints, descriptors) 格式
    # keypoints 可以为空，descriptors 使用灰度特征
    return [], features.reshape(1, -1)

def calculate_similarity(des1, des2):
    """
    计算两个特征的相似度（0-1）
    使用多种距离度量的加权组合
    """
    if des1 is None or des2 is None:
        return 0.0
    
    try:
        # 确保两个描述符的类型一致且为 float32
        des1 = des1.astype(np.float32).flatten()
        des2 = des2.astype(np.float32).flatten()
        
        # 如果维度不同，进行补齐或截断
        min_len = min(len(des1), len(des2))
        des1 = des1[:min_len]
        des2 = des2[:min_len]
        
        # 1. 欧氏距离
        euclidean_dist = np.sqrt(np.sum((des1 - des2) ** 2))
        euclidean_sim = 1.0 / (1.0 + euclidean_dist)
        
        # 2. 曼哈顿距离
        manhattan_dist = np.sum(np.abs(des1 - des2))
        manhattan_sim = 1.0 / (1.0 + manhattan_dist)
        
        # 3. 余弦相似度
        dot_product = np.dot(des1, des2)
        norm1 = np.linalg.norm(des1)
        norm2 = np.linalg.norm(des2)
        
        if norm1 == 0 or norm2 == 0:
            cosine_sim = 0.0
        else:
            cosine_sim = dot_product / (norm1 * norm2)
            cosine_sim = (cosine_sim + 1.0) / 2.0  # 转换到 [0, 1]
        
        # 4. 皮尔逊相关系数
        try:
            mean1 = np.mean(des1)
            mean2 = np.mean(des2)
            std1 = np.std(des1)
            std2 = np.std(des2)
            
            if std1 > 0 and std2 > 0:
                correlation = np.mean((des1 - mean1) * (des2 - mean2)) / (std1 * std2)
                correlation = np.clip(correlation, -1.0, 1.0)
                correlation_sim = (correlation + 1.0) / 2.0  # 转换到 [0, 1]
            else:
                correlation_sim = 1.0 if np.allclose(des1, des2) else 0.0
        except:
            correlation_sim = 0.5
        
        # 加权组合（相对严格的权重）
        # 欧氏距离和曼哈顿距离权重最高，因为它们对差异更敏感
        similarity = (
            euclidean_sim * 0.35 +
            manhattan_sim * 0.30 +
            cosine_sim * 0.20 +
            correlation_sim * 0.15
        )
        
        return min(max(similarity, 0.0), 1.0)
    except:
        return 0.0

def feature_match(query_path, gallery_paths, topk=5):
    """
    基于ORB特征的局部相似度匹配
    """
    _, des1 = extract_orb_features(query_path)
    results = []
    for g in gallery_paths:
        _, des2 = extract_orb_features(g)
        similarity = calculate_similarity(des1, des2)
        results.append((g, similarity))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:topk]

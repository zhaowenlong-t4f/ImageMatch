import cv2
import numpy as np
from scipy import stats

def _read_image_with_chinese_path(img_path):
    """
    解决 OpenCV 无法读取中文路径的问题
    通过读取文件内容后转为 numpy 数组的方式解决
    """
    try:
        with open(img_path, 'rb') as f:
            img_data = np.frombuffer(f.read(), dtype=np.uint8)
        img_bgr = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        return img_bgr
    except:
        return None

def _keypoint_to_tuple(kp):
    """将cv2.KeyPoint对象转换为可序列化的元组"""
    return (kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response, kp.octave, kp.class_id)

def _tuple_to_keypoint(t):
    """将元组转换回cv2.KeyPoint对象"""
    return cv2.KeyPoint(t[0], t[1], t[2], t[3], t[4], t[5], t[6])

def _extract_grayscale_features(img_path):
    """
    提取图像特征，**主要基于形状/边缘而非颜色**
    对颜色变化鲁棒，专注于捕捉图像的几何结构
    """
    img_bgr = _read_image_with_chinese_path(img_path)
    if img_bgr is None:
        return None
    
    # 转换到灰度图
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 计算梯度（对比度），对绝对亮度不敏感
    sobelx = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(sobelx**2 + sobely**2)
    
    # 计算梯度角度（方向）
    gradient_angle = np.arctan2(sobely, sobelx)
    
    features = []
    
    # 1. 梯度方向直方图（HOG特征的一部分，对颜色变化鲁棒）
    angle_hist, _ = np.histogram(gradient_angle.flatten(), bins=64, range=[-np.pi, np.pi])
    angle_hist = angle_hist.astype(np.float32) / (np.sum(angle_hist) + 1e-6)
    features.append(angle_hist * 0.40)  # 权重 40% - 形状方向最重要
    
    # 2. 梯度幅度直方图（边缘强度分布）
    gradient_norm = np.uint8(np.clip(gradient / (np.max(gradient) + 1e-6) * 255, 0, 255))
    gradient_hist, _ = np.histogram(gradient_norm.flatten(), bins=256, range=[0, 256])
    gradient_hist = gradient_hist.astype(np.float32) / (np.sum(gradient_hist) + 1e-6)
    features.append(gradient_hist * 0.30)  # 权重 30% - 边缘强度分布
    
    # 3. 边缘检测（Canny）- 仅关注边缘位置，不关注灰度值
    edges = cv2.Canny(img_gray, 50, 150)
    # 分块边缘密度（8x8网格）
    h, w = edges.shape
    block_h, block_w = max(1, h // 8), max(1, w // 8)
    edge_density = []
    for i in range(8):
        for j in range(8):
            y_start = i * block_h
            y_end = (i+1) * block_h if i < 7 else h
            x_start = j * block_w
            x_end = (j+1) * block_w if j < 7 else w
            edge_block = edges[y_start:y_end, x_start:x_end]
            if edge_block.size == 0:
                density = 0.0
            else:
                density = float(np.sum(edge_block > 0)) / edge_block.size
            edge_density.append(density)
    edge_density = np.asarray(edge_density, dtype=np.float32)
    features.append(edge_density * 0.20)  # 权重 20% - 边缘分布
    
    # 4. 分块梯度统计（8x8 网格）
    block_features = []
    grad_max = np.max(gradient)
    if grad_max == 0:
        grad_max = 1e-6
    for i in range(8):
        for j in range(8):
            y_start = i * block_h
            y_end = (i+1) * block_h if i < 7 else h
            x_start = j * block_w
            x_end = (j+1) * block_w if j < 7 else w
            grad_block = gradient[y_start:y_end, x_start:x_end]
            if grad_block.size == 0:
                grad_mean = 0.0
            else:
                grad_mean = float(np.mean(grad_block) / grad_max)
            block_features.append(grad_mean)
    block_features = np.asarray(block_features, dtype=np.float32)
    features.append(block_features * 0.10)  # 权重 10% - 分块梯度强度
    
    # 组合所有特征
    combined_features = np.concatenate(features).astype(np.float32)
    combined_features = np.clip(combined_features, 0, 1)
    return combined_features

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
    对颜色变化但形状相同的图片有高相似度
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
        
        # 1. 皮尔逊相关系数（最对颜色变化鲁棒）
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
        
        # 2. 余弦相似度（结构相似性）
        dot_product = np.dot(des1, des2)
        norm1 = np.linalg.norm(des1)
        norm2 = np.linalg.norm(des2)
        
        if norm1 == 0 or norm2 == 0:
            cosine_sim = 0.0
        else:
            cosine_sim = dot_product / (norm1 * norm2)
            cosine_sim = (cosine_sim + 1.0) / 2.0  # 转换到 [0, 1]
        
        # 3. 欧氏距离（精确度）
        euclidean_dist = np.sqrt(np.sum((des1 - des2) ** 2))
        euclidean_sim = 1.0 / (1.0 + euclidean_dist)
        
        # 加权组合
        # 高度优先皮尔逊相关系数（对颜色偏移最鲁棒）
        # 其次余弦相似度（捕捉结构）
        # 最后欧氏距离（精确度作为微调）
        similarity = (
            correlation_sim * 0.50 +      # 皮尔逊相关系数 50% - 最鲁棒
            cosine_sim * 0.35 +            # 余弦相似度 35% - 结构
            euclidean_sim * 0.15           # 欧氏距离 15% - 精确度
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

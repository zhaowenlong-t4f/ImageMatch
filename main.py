import argparse
import os
import yaml
from matcher.feature import feature_match, extract_orb_features, calculate_similarity
from feature_store.feature_store import FeatureStore
from svn_sync.svn_sync import SvnSync

def load_config(config_path='config.yaml'):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f'配置文件 {config_path} 不存在')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_gallery(gallery_dir):
    """递归加载图库中所有图片（包括多级子文件夹）"""
    images = []
    if not os.path.exists(gallery_dir):
        return images
    for root, dirs, files in os.walk(gallery_dir):
        for fname in files:
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                images.append(os.path.join(root, fname))
    return images

def rebuild_features(gallery_dir, feature_store_path):
    """全量重建特征持久化"""
    # 确保feature_store目录存在
    feature_store_dir = os.path.dirname(feature_store_path)
    if feature_store_dir and not os.path.exists(feature_store_dir):
        os.makedirs(feature_store_dir, exist_ok=True)
    print(f'正在全量重建特征库: {gallery_dir} -> {feature_store_path}')
    store = FeatureStore(feature_store_path)
    store.rebuild_all(gallery_dir, extract_func=extract_orb_features)

def main():
    parser = argparse.ArgumentParser(description='ImageMatch: 图片相似度检索工具')
    parser.add_argument('--query', help='待检索图片路径')
    parser.add_argument('--config', default='config.yaml', help='配置文件路径')
    parser.add_argument('--topk', type=int, default=5, help='返回最相似的前K张图片')
    parser.add_argument('--rebuild-features', action='store_true', help='全量重建本地特征持久化')
    parser.add_argument('--sync-svn', action='store_true', help='执行SVN同步')
    parser.add_argument('--no-svn', action='store_true', help='禁用SVN同步（即使指定了--sync-svn也不执行）')
    args = parser.parse_args()

    config = load_config(args.config)
    gallery_dir = config.get('gallery_path', './gallery/')
    feature_store_path = config.get('feature_store_path', './feature_store/features.pkl')
    svn_url = config.get('svn_url', None)

    # SVN同步与特征更新
    if args.sync_svn and not args.no_svn and svn_url:
        print(f'执行SVN同步: {svn_url}')
        svn = SvnSync(svn_url, gallery_dir)
        svn.update()
        # SVN同步后，自动更新变更文件特征
        changed_files = svn.detect_changes()
        if changed_files:
            print(f'检测到 {len(changed_files)} 个变更文件，更新特征...')
            feature_store_dir = os.path.dirname(feature_store_path)
            if feature_store_dir and not os.path.exists(feature_store_dir):
                os.makedirs(feature_store_dir, exist_ok=True)
            store = FeatureStore(feature_store_path)
            store.load()
            changed_full_paths = [os.path.join(gallery_dir, f) for f in changed_files]
            store.update(changed_full_paths, extract_func=extract_orb_features)
            print('特征更新完成')

    # 全量重建特征
    if args.rebuild_features:
        rebuild_features(gallery_dir, feature_store_path)
        return

    # 匹配查询
    if not args.query:
        print('请指定 --query 参数进行图片匹配，或使用 --rebuild-features 重建特征')
        return

    # 检查特征库是否存在
    if not os.path.exists(feature_store_path):
        print('❌ 错误: 特征库不存在！')
        print('请先执行以下命令进行全量构建:')
        print('  python main.py --rebuild-features')
        return

    # 加载特征库
    store = FeatureStore(feature_store_path)
    store.load()
    gallery_features = store.features
    
    if not gallery_features:
        print('❌ 特征库为空！')
        return

    # 提取查询图片的特征
    _, query_features = extract_orb_features(args.query)
    
    if query_features is None:
        print(f'❌ 错误: 无法读取查询图片 {args.query}')
        return

    # 计算与图库中所有图片的相似度
    results = []
    for gallery_path, gallery_feature in gallery_features.items():
        if gallery_feature is None or gallery_feature[0] is None:
            continue
        # 获取存储的特征（是一个元组 (keypoints, descriptors)）
        gallery_descriptor = gallery_feature[1] if isinstance(gallery_feature, tuple) else gallery_feature
        similarity = calculate_similarity(query_features, gallery_descriptor)
        results.append((gallery_path, similarity))
    
    results.sort(key=lambda x: x[1], reverse=True)
    results = results[:args.topk]

    print('\n========== 匹配结果 ==========')
    for i, (path, score) in enumerate(results, 1):
        img_name = os.path.basename(path)
        similarity_percent = score * 100
        print(f'{i}. 图片: {img_name}')
        print(f'   路径: {path}')
        print(f'   相似度: {score:.4f} ({similarity_percent:.2f}%)')

if __name__ == '__main__':
    main()

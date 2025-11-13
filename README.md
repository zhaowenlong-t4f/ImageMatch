# ImageMatch

ImageMatch 是一个基于 Python 的图片相似度检索与版本管理工具。支持 SVN 远程图库同步、本地特征持久化、基于结构和对比度的智能相似度匹配，并输出百分比相似度结果。

## 功能简介
- 支持配置 SVN 地址，自动同步图库图片
- 图库图片特征本地持久化，变更自动更新
- 基于直方图均衡化和梯度特征的鲁棒相似度计算，有效忽略颜色差异
- 相似度结果支持百分比显示，更直观的相似度表示
- 匹配结果按相似度降序输出，包含图片、路径及百分比相似度
- 支持批量图库图片导入与快速检索

## 快速开始
1. 安装依赖：`pip install -r requirements.txt`
2. 配置 SVN 地址与本地图库路径（详见下方配置说明）
3. 首次全量重建特征库：`python main.py --rebuild-features`
4. 执行图片匹配查询：`python main.py --query your_image.jpg`

## 依赖
- Python 3.8+
- numpy
- opencv-python
- Pillow
- scikit-learn
- pysvn 或 svn

## 目录结构
- main.py                主程序入口
- matcher/               匹配算法实现（灰度特征、phash、局部相似度等）
- gallery/               本地图库图片目录
- svn_sync/              SVN 同步与图库变更检测模块
- feature_store/         特征持久化模块
- requirements.txt       依赖列表
- README.md              项目说明文档

## 配置说明
编辑 `config.yaml` 配置文件，示例如下：
```yaml
svn_url: "https://svn.example.com/repo/gallery"
gallery_path: "./gallery/"
feature_store_path: "./feature_store/features.pkl"
```

## 使用示例

### 1. 首次全量重建特征库
```bash
python main.py --rebuild-features
```

### 2. SVN 同步并自动更新变更特征
```bash
python main.py --sync-svn
```
系统将自动：
- 从 SVN 拉取最新图库
- 检测变更图片文件
- 更新本地特征持久化

### 3. 执行图片匹配查询

#### 基础查询（不进行SVN同步）
```bash
python main.py --query ./test.jpg --topk 5
```

#### 带SVN同步的查询
```bash
python main.py --sync-svn --query ./test.jpg --topk 5
```

输出结果示例：
```
========== 匹配结果 ==========
1. 图片: similar_1.jpg
   路径: ./gallery/similar_1.jpg
   相似度: 0.8523 (85.23%)

2. 图片: similar_2.jpg
   路径: ./gallery/similar_2.jpg
   相似度: 0.7812 (78.12%)
```

### 4. 完整工作流示例

#### 标准工作流（推荐）
```bash
# SVN 同步 + 自动特征更新 + 图片匹配
python main.py --sync-svn --query ./test.jpg --topk 10
```

#### 仅本地查询工作流
```bash
# 跳过SVN同步，仅使用本地图库进行匹配
python main.py --query ./test.jpg --topk 10
```

#### 禁用SVN同步
```bash
# 即使指定了 --sync-svn，也会跳过SVN同步步骤
python main.py --sync-svn --query ./test.jpg --topk 10 --no-svn
```

**特征库检查：** 执行匹配查询前会自动检查特征库是否存在。如果特征库不存在，系统会给出错误提示并指导用户先执行 `--rebuild-features` 命令。

## 算法说明

### 特征提取
系统采用多维度特征组合方案，重点关注图像结构而非颜色：
- **直方图均衡化**（35%）：消除整体亮度差异，提高结构相似度的识别能力
- **梯度直方图**（30%）：捕捉图像的对比度和边缘信息
- **边缘检测**（15%）：使用 Canny 算法检测图像边缘
- **分块梯度统计**（15%）：分析空间分布中的局部结构差异
- **全局统计**（5%）：整体梯度统计特征

### 相似度计算
采用多种距离度量的加权组合方案：
- **欧氏距离**（35%）：特征空间中的直线距离
- **曼哈顿距离**（30%）：城市街区距离，对离群值更敏感
- **余弦相似度**（20%）：方向一致性度量
- **皮尔逊相关系数**（15%）：线性相关性度量

这种组合方案能够：
✓ 有效忽略整体亮度变化（如颜色差异导致的灰度变化）
✓ 专注于图像的结构和纹理特征
✓ 提供更鲁棒的相似度评分

## 开发计划
1. ✓ 搭建项目基础目录结构与模块文件
2. ✓ 实现 SVN 同步与图库变更检测模块
3. ✓ 实现特征提取与持久化模块
4. ✓ 实现基于结构和梯度的图片相似度匹配与排序
5. ✓ 实现主流程与结果输出（支持百分比显示）
6. ✓ 优化特征提取算法，降低颜色差异的影响
7. 后续优化方向：
   - 支持更多图片格式
   - 增加相似度阈值过滤
   - 支持导出匹配结果为 HTML 报告
   - 添加单元测试与集成测试
   - 性能优化和批量处理支持
   - GPU 加速（可选）

## 贡献
欢迎提交 issue 和 PR。

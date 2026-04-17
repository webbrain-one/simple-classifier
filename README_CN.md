# 图像分类器

中文 | [English](README.md)

基于传统机器学习的图像分类系统，支持多种特征提取方法和分类算法。

## 特性

### 特征提取

| 类型 | 方法 | 说明 |
|------|------|------|
| 关键点特征 | SIFT | 尺度不变特征变换 |
| 密集特征 | HOG | 梯度方向直方图 |
| 密集特征 | LBP | 多尺度局部二值模式 |
| **融合特征** | fused | HOG + LBP + 颜色直方图 |
| 融合特征 | hog_lbp | HOG + LBP |
| 融合特征 | hog_color | HOG + 颜色直方图 |

### 分类器

| 分类器 | 特点 |
|--------|------|
| SVM | 支持线性、RBF、多项式核 |
| Random Forest | 集成方法，鲁棒性好 |
| XGBoost | 效果优秀 |
| KNN | 简单基线 |

### CIFAR-10 准确率

| 特征 | SVM-rbf | XGBoost |
|------|---------|---------|
| HOG | 50.7% | 47.1% |
| **Fused** | **53.9%** | **51.8%** |

## 安装

```bash
pip install -r requirements.txt

# macOS 需要 libomp (XGBoost 依赖)
brew install libomp
```

## 使用

### 命令行

```bash
# 完整流程
python main.py all -m 500

# 指定特征类型
python main.py all -f fused hog lbp -m 500

# 指定分类器
python main.py all -m 500 -c xgboost svm

# 保存结果到数据库
python main.py all -m 500 --save-to-db

# 分步执行
python main.py extract -m 500    # 提取特征
python main.py train -m 500      # 训练模型
python main.py classify -m 500   # 评估模型

# 可视化
python main.py visualize <experiment_id>
```

### Python API

```python
from src.classifier import ImageClassifier

# 创建分类器
clf = ImageClassifier('fused')  # 推荐: fused, hog, lbp

# 训练
clf.train_all(max_samples=500)

# 预测
import cv2
image = cv2.imread('test.jpg')
result = clf.predict_class(image, classifier_type='xgboost')
print(f'类别: {result}')

# 评估
correct, total = clf.evaluate(classifier_type='svm', kernel='rbf', max_samples=100)
print(f'准确率: {correct}/{total} = {correct/total*100:.1f}%')
```

## 项目结构

```
simple-classifier/
├── config/
│   └── settings.py        # 配置文件
├── src/
│   ├── classifier.py      # 核心分类器
│   ├── features/
│   │   └── extractor.py   # 特征提取
│   ├── database/          # 数据库操作
│   └── visualization/     # 可视化
├── data/
│   ├── train_set/         # 训练数据
│   └── test_set/          # 测试数据
├── models/                # 保存的模型
├── main.py
└── requirements.txt
```

## 数据格式

```
data/
├── train_set/
│   ├── airplane/
│   │   ├── airplane (1).png
│   │   └── ...
│   ├── automobile/
│   └── ...
└── test_set/
    └── ...
```

### 数据来源

本项目使用 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 数据集进行图像分类。CIFAR-10 包含：

- 60,000 张 32x32 彩色图像，共 10 个类别
- 50,000 张训练图像，10,000 张测试图像
- 类别：airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

下载并解压数据集：

```bash
# 从官方源下载
wget https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar -xzf cifar-10-python.tar.gz

# 或使用提供的脚本转换为图像文件
python scripts/prepare_cifar10.py
```

> **注意**：`data/` 目录未包含在仓库中，请单独下载数据集。

## 配置

编辑 `config/settings.py`：

```python
# 分类器参数
CLASSIFIER_PARAMS = {
    'svm': {'C': 10.0, 'gamma': 'scale'},
    'random_forest': {'n_estimators': 200, 'max_depth': 20},
    'xgboost': {'n_estimators': 200, 'max_depth': 8},
    'knn': {'n_neighbors': 10},
}

# 词汇表大小
VOCABULARY_SIZE = 200
```

## 注意事项

- 小图像（如 CIFAR-10 32x32）推荐使用 `fused` 或 `hog` 特征
- 关键点特征 (SIFT) 在小图像上效果不佳
- 默认不保存到数据库，需要时加 `--save-to-db`

## License

MIT

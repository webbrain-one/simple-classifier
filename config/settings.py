"""Configuration Module - Centralized configuration management"""
import os
from pathlib import Path
from typing import Dict, List, Tuple

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 数据目录
DATA_DIR = PROJECT_ROOT / 'data'
TRAIN_DIR = DATA_DIR / 'train_set'
TEST_DIR = DATA_DIR / 'test_set'
MODEL_DIR = PROJECT_ROOT / 'models'
TEMP_DIR = DATA_DIR / 'temp'

# 数据库配置
DATABASE_CONFIG = {
    'host': os.getenv('DB_HOST', '127.0.0.1'),
    'port': int(os.getenv('DB_PORT', 3306)),
    'user': os.getenv('DB_USER', 'root'),
    'password': os.getenv('DB_PASSWORD', ''),
    'database': os.getenv('DB_NAME', 'classdata'),
    'charset': 'utf8',
}

# 特征类型配置
# 关键点特征: sift, brisk, akaze（不定数量特征点）
# 密集特征: hog, lbp（整图一个特征向量）
# 融合特征: fused, hog_lbp, hog_color
FEATURE_TYPES: List[str] = ['sift', 'hog', 'lbp', 'fused']

# 特征维度映射
FEATURE_DIMENSIONS: Dict[str, int] = {
    'sift': 128,
    'orb': 32,
    'brisk': 64,
    'akaze': 61,
    'hog': 1764,      # 32x32 图像，4x4 cell
    'lbp': 54,        # 多尺度 radius=1,2,3
    'fused': 1866,    # HOG(1764) + LBP(54) + Color(48)
    'hog_lbp': 1818,  # HOG(1764) + LBP(54)
    'hog_color': 1812, # HOG(1764) + Color(48)
}

# 分类器类型
CLASSIFIER_TYPES: List[str] = ['svm', 'random_forest', 'xgboost', 'knn']

# SVM 核函数配置
SVM_KERNELS: List[str] = ['linear', 'rbf', 'poly']

# 分类器参数
CLASSIFIER_PARAMS = {
    'svm': {
        'C': 10.0,
        'gamma': 'scale',
        'degree': 3,
    },
    'random_forest': {
        'n_estimators': 200,
        'max_depth': 20,
        'n_jobs': -1,
    },
    'xgboost': {
        'n_estimators': 200,
        'max_depth': 8,
        'learning_rate': 0.1,
        'n_jobs': -1,
    },
    'knn': {
        'n_neighbors': 10,
        'n_jobs': -1,
    },
}

# 词汇表大小（K-means 聚类中心数）
VOCABULARY_SIZE = 200

# K-means 参数
KMEANS_CRITERIA = {
    'max_iter': 20,
    'epsilon': 0.1,
    'attempts': 20,
}

# CIFAR-10 类别名称
CLASS_NAMES: Tuple[str, ...] = (
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
)


def get_model_path(feature_type: str, classifier_type: str, kernel: str = None) -> Path:
    """
    生成模型文件路径

    Args:
        feature_type: 特征类型
        classifier_type: 分类器类型 (svm, random_forest, xgboost, knn)
        kernel: SVM 核函数 (仅 SVM 需要)
    """
    if classifier_type == 'svm' and kernel:
        model_names = {
            'linear': 'svm_linear.pkl',
            'rbf': 'svm_rbf.pkl',
            'poly': 'svm_poly.pkl',
        }
        filename = model_names.get(kernel, 'svm_model.pkl')
    else:
        filename = f'{classifier_type}.pkl'

    return MODEL_DIR / feature_type / filename


def get_vocabulary_path(feature_type: str) -> Path:
    """生成词汇表文件路径"""
    return TEMP_DIR / feature_type / 'vocabulary.npy'


def get_feature_cache_path(feature_type: str, data_type: str) -> Path:
    """生成特征向量缓存路径"""
    return TEMP_DIR / feature_type / 'cache' / f'{data_type}.npz'


def get_feature_path(feature_type: str) -> Path:
    """生成特征文件目录路径"""
    return TEMP_DIR / feature_type

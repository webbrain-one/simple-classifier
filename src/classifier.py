"""Image Classifier - Supporting multiple features and classifiers"""
import cv2
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import random

from config.settings import (
    get_model_path, get_vocabulary_path, get_feature_cache_path,
    CLASS_NAMES, TRAIN_DIR, TEST_DIR,
    VOCABULARY_SIZE, CLASSIFIER_PARAMS, FEATURE_TYPES, CLASSIFIER_TYPES, SVM_KERNELS, KMEANS_CRITERIA
)
from src.features import FeatureExtractor
from src.database import DatabaseWriter


class ImageClassifier:
    """
    Image Classifier

    Supported features:
    - Keypoint features (SIFT, ORB, BRISK, AKAZE): Bag-of-Words model
    - Dense features (HOG, LBP): Direct classification

    Supported classifiers:
    - SVM (linear, rbf, poly)
    - Random Forest
    - XGBoost
    - KNN
    """

    def __init__(self, feature_type: str = 'sift'):
        self.feature_type = feature_type.lower()
        self._extractor = FeatureExtractor(feature_type)
        self._centers: Optional[np.ndarray] = None
        self._models: Dict[str, Union[object, Dict]] = {}
        self._is_dense = self._extractor.is_dense

    # ==================== Feature Extraction ====================

    def extract_features(
        self,
        image_dir: Path,
        class_names: Tuple[str, ...] = None,
        max_samples: int = None,
        max_features: int = None
    ) -> np.ndarray:
        """Extract keypoint features for building vocabulary"""
        if self._is_dense:
            print('  Dense features do not require this step')
            return np.float32([])

        class_names = class_names or CLASS_NAMES
        all_features = []

        for class_name in class_names:
            class_dir = image_dir / class_name
            features = self._extract_keypoints_from_directory(class_dir, max_samples)

            if len(features) > 0:
                all_features.append(features)
                print(f'  {class_name}: {len(features)} feature points')

        if not all_features:
            return np.float32([])

        all_features = np.vstack(all_features).astype(np.float32)
        print(f'  Total: {len(all_features)} feature points')

        if max_features and len(all_features) > max_features:
            indices = random.sample(range(len(all_features)), max_features)
            all_features = all_features[indices]
            print(f'  Sampled: {len(all_features)} feature points')

        return all_features

    def _extract_keypoints_from_directory(self, directory: Path, max_samples: int = None) -> np.ndarray:
        """Extract keypoint features from directory"""
        image_files = self._get_image_files(directory, max_samples)
        features = []

        for image_path in image_files:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            desc = self._extractor.extract_descriptors(image)
            if desc is not None:
                features.append(desc)

        return np.vstack(features).astype(np.float32) if features else np.float32([])

    def _get_image_files(self, directory: Path, max_samples: int = None) -> List[Path]:
        """Get list of image files"""
        files = sorted([
            f for f in directory.iterdir()
            if f.suffix.lower() in ('.png', '.jpg', '.jpeg')
        ])
        return files[:max_samples] if max_samples else files

    # ==================== Vocabulary ====================

    def build_vocabulary(self, features: np.ndarray, save: bool = True) -> np.ndarray:
        """Build visual vocabulary"""
        if self._is_dense:
            print('  Dense features do not require vocabulary')
            return None

        if len(features) < VOCABULARY_SIZE:
            print(f'  Warning: Feature points ({len(features)}) < vocabulary size ({VOCABULARY_SIZE}), skipping')
            return None

        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            KMEANS_CRITERIA['max_iter'],
            KMEANS_CRITERIA['epsilon']
        )

        _, _, centers = cv2.kmeans(
            features, VOCABULARY_SIZE, None,
            criteria, KMEANS_CRITERIA['attempts'],
            cv2.KMEANS_RANDOM_CENTERS
        )

        self._centers = centers
        print(f'  Vocabulary: {len(centers)} cluster centers')

        if save:
            self.save_vocabulary()

        return centers

    def load_vocabulary(self) -> np.ndarray:
        """Load vocabulary"""
        if self._is_dense:
            return None
        if self._centers is None:
            path = get_vocabulary_path(self.feature_type)
            self._centers = np.load(str(path))
        return self._centers

    def save_vocabulary(self):
        """Save vocabulary"""
        if self._is_dense:
            return
        path = get_vocabulary_path(self.feature_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path), self._centers)

    # ==================== Feature Vectors ====================

    def _compute_feature_vector(self, image: np.ndarray) -> np.ndarray:
        """Compute feature vector for a single image"""
        desc = self._extractor.extract_descriptors(image)

        if self._is_dense:
            return desc

        if self._centers is None:
            self.load_vocabulary()

        vector = np.zeros(VOCABULARY_SIZE, dtype=np.float32)
        if desc is None or len(desc) == 0:
            return vector.reshape(1, -1)

        distances = np.linalg.norm(self._centers[:, np.newaxis] - desc, axis=2)
        nearest = np.argmin(distances, axis=0)
        np.add.at(vector, nearest, 1)

        return vector.reshape(1, -1)

    def _compute_feature_vectors_batch(
        self,
        image_dir: Path,
        class_names: Tuple[str, ...] = None,
        max_samples: int = None,
        use_cache: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch compute feature vectors"""
        class_names = class_names or CLASS_NAMES
        cache_path = get_feature_cache_path(self.feature_type, image_dir.name)

        if use_cache and cache_path.exists():
            cached = np.load(str(cache_path), allow_pickle=True)
            data, labels = cached['data'], cached['labels']
            print(f'  Loaded cache: {len(labels)} samples')
            return data, labels

        if not self._is_dense:
            self.load_vocabulary()

        data_list = []
        labels_list = []

        for class_idx, class_name in enumerate(class_names):
            class_dir = image_dir / class_name
            image_files = self._get_image_files(class_dir, max_samples)

            class_vectors = []
            for image_path in image_files:
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                vec = self._compute_feature_vector(image)
                class_vectors.append(vec)

            if class_vectors:
                class_data = np.vstack(class_vectors)
                data_list.append(class_data)
                labels_list.append(np.full(len(class_data), class_idx, dtype=np.float32))
                print(f'  {class_name}: {len(class_data)} samples')

        feature_dim = VOCABULARY_SIZE if not self._is_dense else self._extractor.dimension
        data = np.vstack(data_list) if data_list else np.float32([]).reshape(0, feature_dim)
        labels = np.concatenate(labels_list) if labels_list else np.float32([])

        if use_cache and len(data) > 0:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(str(cache_path), data=data, labels=labels)
            print(f'  Cache saved: {cache_path}')

        return data, labels

    # ==================== Training ====================

    def train(
        self,
        train_dir: Path = None,
        classifier_type: str = 'svm',
        kernel: str = 'rbf',
        max_samples: int = None,
        use_cache: bool = True
    ):
        """Train classifier"""
        train_dir = train_dir or TRAIN_DIR

        data, labels = self._compute_feature_vectors_batch(
            train_dir, max_samples=max_samples, use_cache=use_cache
        )

        model = self._create_classifier(classifier_type, kernel)
        model.fit(data, labels)

        self._save_model(model, classifier_type, kernel)
        clf_name = f"{classifier_type}-{kernel}" if classifier_type == 'svm' else classifier_type
        print(f'  {clf_name} training completed')

    def train_all(
        self,
        train_dir: Path = None,
        classifiers: List[str] = None,
        max_samples: int = None,
        use_cache: bool = True
    ):
        """Train all classifiers"""
        train_dir = train_dir or TRAIN_DIR
        classifiers = classifiers or CLASSIFIER_TYPES

        # Compute feature vectors only once
        data, labels = self._compute_feature_vectors_batch(
            train_dir, max_samples=max_samples, use_cache=use_cache
        )

        for clf_type in classifiers:
            if clf_type == 'svm':
                for kernel in SVM_KERNELS:
                    print(f'  Training SVM-{kernel}...')
                    model = self._create_classifier(clf_type, kernel)
                    model.fit(data, labels)
                    self._save_model(model, clf_type, kernel)
            else:
                print(f'  Training {clf_type}...')
                model = self._create_classifier(clf_type)
                model.fit(data, labels)
                self._save_model(model, clf_type)

    def _create_classifier(self, classifier_type: str, kernel: str = None):
        """Create classifier instance"""
        params = CLASSIFIER_PARAMS.get(classifier_type, {})

        if classifier_type == 'svm':
            from sklearn import svm
            svm_params = {'C': params['C']}
            if kernel == 'rbf':
                svm_params['gamma'] = params['gamma']
            elif kernel == 'poly':
                svm_params['degree'] = params['degree']
            return svm.SVC(kernel=kernel, **svm_params)

        elif classifier_type == 'random_forest':
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(**params)

        elif classifier_type == 'xgboost':
            from xgboost import XGBClassifier
            return XGBClassifier(**params, eval_metric='mlogloss')

        elif classifier_type == 'knn':
            from sklearn.neighbors import KNeighborsClassifier
            return KNeighborsClassifier(**params)

        else:
            raise ValueError(f"Unsupported classifier: {classifier_type}")

    def _save_model(self, model, classifier_type: str, kernel: str = None):
        """Save model"""
        path = get_model_path(self.feature_type, classifier_type, kernel)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, str(path))

        # Internal cache
        if classifier_type == 'svm' and kernel:
            if 'svm' not in self._models:
                self._models['svm'] = {}
            self._models['svm'][kernel] = model
        else:
            self._models[classifier_type] = model

    def _load_model(self, classifier_type: str, kernel: str = None):
        """Load model"""
        path = get_model_path(self.feature_type, classifier_type, kernel)
        model = joblib.load(str(path))

        if classifier_type == 'svm' and kernel:
            if 'svm' not in self._models:
                self._models['svm'] = {}
            self._models['svm'][kernel] = model
        else:
            self._models[classifier_type] = model

        return model

    def _get_model(self, classifier_type: str, kernel: str = None):
        """Get model (load or return cached)"""
        if classifier_type == 'svm':
            if 'svm' not in self._models or kernel not in self._models.get('svm', {}):
                return self._load_model(classifier_type, kernel)
            return self._models['svm'][kernel]
        else:
            if classifier_type not in self._models:
                return self._load_model(classifier_type)
            return self._models[classifier_type]

    # ==================== Prediction ====================

    def predict(
        self,
        image: np.ndarray,
        classifier_type: str = 'svm',
        kernel: str = 'rbf'
    ) -> int:
        """Predict image class index"""
        model = self._get_model(classifier_type, kernel if classifier_type == 'svm' else None)
        vec = self._compute_feature_vector(image)
        return int(model.predict(vec)[0])

    def predict_class(
        self,
        image: np.ndarray,
        classifier_type: str = 'svm',
        kernel: str = 'rbf'
    ) -> str:
        """Predict image class name"""
        return CLASS_NAMES[self.predict(image, classifier_type, kernel)]

    def evaluate(
        self,
        test_dir: Path = None,
        classifier_type: str = 'svm',
        kernel: str = 'rbf',
        experiment_id: str = None,
        max_samples: int = None,
        use_cache: bool = True
    ) -> Tuple[int, int]:
        """Evaluate classifier"""
        test_dir = test_dir or TEST_DIR
        db = DatabaseWriter() if experiment_id else None

        data, labels = self._compute_feature_vectors_batch(
            test_dir, max_samples=max_samples, use_cache=use_cache
        )

        model = self._get_model(classifier_type, kernel if classifier_type == 'svm' else None)
        predictions = model.predict(data)

        correct = int(np.sum(predictions == labels))
        total = len(labels)

        clf_name = f"{classifier_type}-{kernel}" if classifier_type == 'svm' else classifier_type

        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_mask = labels == class_idx
            class_total = int(np.sum(class_mask))
            class_correct = int(np.sum(predictions[class_mask] == class_idx))

            acc = class_correct / class_total * 100 if class_total > 0 else 0
            print(f'  {class_name}: {class_correct}/{class_total} ({acc:.1f}%)')

            if db:
                db.store_total(class_name, clf_name, self.feature_type, class_correct, class_total, experiment_id)

        if db:
            db.store_total('total', clf_name, self.feature_type, correct, total, experiment_id)

        return correct, total

    # ==================== Utilities ====================

    def clear_cache(self):
        """Clear cache"""
        import shutil
        cache_dir = get_feature_cache_path(self.feature_type, '').parent
        if cache_dir.exists():
            shutil.rmtree(cache_dir)


def run_pipeline(
    feature_types: List[str] = None,
    classifiers: List[str] = None,
    max_samples: int = None,
    max_features: int = 100000,
    experiment_id: str = None,
    use_cache: bool = True,
    save_to_db: bool = False
):
    """Run full classification pipeline"""
    from src.utils import create_experiment_id

    feature_types = feature_types or FEATURE_TYPES
    classifiers = classifiers or CLASSIFIER_TYPES

    # Default: do not save to database
    if save_to_db and experiment_id is None:
        experiment_id = create_experiment_id()

    if experiment_id:
        print(f'Experiment ID: {experiment_id}\n')

    for ft in feature_types:
        print(f'\n{"="*50}')
        print(f'Feature Type: {ft.upper()}')
        print('='*50)

        clf = ImageClassifier(ft)

        # Keypoint features require vocabulary
        if not clf._is_dense:
            print('\n[1/3] Extracting features and building vocabulary...')
            features = clf.extract_features(TRAIN_DIR, max_samples=max_samples, max_features=max_features)
            vocab = clf.build_vocabulary(features)

            # Skip if insufficient features
            if vocab is None:
                print(f'  Skipping {ft.upper()} feature type')
                continue
        else:
            print('\n[1/2] Dense features, skipping vocabulary...')

        # Train all classifiers
        step_num = '2/3' if not clf._is_dense else '1/2'
        print(f'\n[{step_num}] Training classifiers...')
        clf.train_all(TRAIN_DIR, classifiers=classifiers, max_samples=max_samples, use_cache=use_cache)

        # Evaluate
        step_num = '3/3' if not clf._is_dense else '2/2'
        print(f'\n[{step_num}] Evaluating classifiers...')

        for clf_type in classifiers:
            if clf_type == 'svm':
                for kernel in SVM_KERNELS:
                    print(f'\n--- SVM-{kernel} ---')
                    correct, total = clf.evaluate(
                        TEST_DIR, clf_type, kernel, experiment_id,
                        max_samples=max_samples, use_cache=use_cache
                    )
                    acc = correct / total * 100 if total > 0 else 0
                    print(f'  Accuracy: {correct}/{total} ({acc:.1f}%)')
            else:
                print(f'\n--- {clf_type.upper()} ---')
                correct, total = clf.evaluate(
                    TEST_DIR, clf_type, experiment_id=experiment_id,
                    max_samples=max_samples, use_cache=use_cache
                )
                acc = correct / total * 100 if total > 0 else 0
                print(f'  Accuracy: {correct}/{total} ({acc:.1f}%)')

    if experiment_id:
        print(f'\nExperiment ID: {experiment_id}')

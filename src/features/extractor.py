"""Feature Extractor - Supporting keypoint features, dense features, and feature fusion"""
import cv2
import numpy as np
from typing import Optional
from config.settings import FEATURE_DIMENSIONS


class FeatureExtractor:
    """
    Image Feature Extractor

    Supports three types:
    - Keypoint features: SIFT, ORB, BRISK, AKAZE
    - Dense features: HOG, LBP
    - Fused features: fused (HOG + LBP + Color Histogram)
    """

    KEYPOINT_FEATURES = ('sift', 'orb', 'brisk', 'akaze')
    DENSE_FEATURES = ('hog', 'lbp')
    FUSED_FEATURES = ('fused', 'hog_lbp', 'hog_color')

    def __init__(self, feature_type: str = 'sift'):
        self.feature_type = feature_type.lower()
        self._dimension = FEATURE_DIMENSIONS.get(self.feature_type, 128)
        self._is_dense = self.feature_type in self.DENSE_FEATURES or self.feature_type in self.FUSED_FEATURES

        if self.feature_type in self.KEYPOINT_FEATURES:
            self._detector = self._create_detector()

    def _create_detector(self):
        detectors = {
            'sift': cv2.SIFT_create,
            'orb': cv2.ORB_create,
            'brisk': cv2.BRISK_create,
            'akaze': cv2.AKAZE_create,
        }
        if self.feature_type not in detectors:
            raise ValueError(f"Unsupported feature type: {self.feature_type}")
        return detectors[self.feature_type]()

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_dense(self) -> bool:
        return self._is_dense

    def extract_descriptors(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract features from image"""
        if self.feature_type in self.KEYPOINT_FEATURES:
            return self._extract_keypoint_descriptors(image)
        elif self.feature_type == 'hog':
            return self._extract_hog(image)
        elif self.feature_type == 'lbp':
            return self._extract_lbp(image)
        elif self.feature_type == 'fused':
            return self._extract_fused(image)
        elif self.feature_type == 'hog_lbp':
            return self._extract_hog_lbp(image)
        elif self.feature_type == 'hog_color':
            return self._extract_hog_color(image)
        else:
            raise ValueError(f"Unsupported feature type: {self.feature_type}")

    def _extract_keypoint_descriptors(self, image: np.ndarray) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, descriptors = self._detector.detectAndCompute(gray, None)
        return descriptors

    def _extract_hog(self, image: np.ndarray) -> np.ndarray:
        """Extract HOG features"""
        from skimage.feature import hog

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        h, w = gray.shape
        pixels_per_cell = (4, 4) if h <= 64 else (8, 8)

        feature = hog(
            gray, orientations=9,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=(2, 2),
            block_norm='L2-Hys',
            feature_vector=True
        )
        return feature.reshape(1, -1).astype(np.float32)

    def _extract_lbp(self, image: np.ndarray) -> np.ndarray:
        """Extract multi-scale LBP features"""
        from skimage.feature import local_binary_pattern

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        features = []
        for radius in [1, 2, 3]:
            n_points = 8 * radius
            lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
            n_bins = n_points + 2
            hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
            features.extend(hist)

        return np.array(features, dtype=np.float32).reshape(1, -1)

    def _extract_color_histogram(self, image: np.ndarray, bins: int = 16) -> np.ndarray:
        """Extract color histogram features"""
        if len(image.shape) == 2:
            hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            return hist.astype(np.float32)

        features = []
        for i in range(3):  # B, G, R channels
            hist = cv2.calcHist([image], [i], None, [bins], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            features.extend(hist)

        return np.array(features, dtype=np.float32)

    def _extract_fused(self, image: np.ndarray) -> np.ndarray:
        """Extract fused features: HOG + LBP + Color Histogram"""
        hog_feat = self._extract_hog(image).flatten()
        lbp_feat = self._extract_lbp(image).flatten()
        color_feat = self._extract_color_histogram(image, bins=16)
        return np.hstack([hog_feat, lbp_feat, color_feat]).reshape(1, -1).astype(np.float32)

    def _extract_hog_lbp(self, image: np.ndarray) -> np.ndarray:
        """Extract HOG + LBP fused features"""
        hog_feat = self._extract_hog(image).flatten()
        lbp_feat = self._extract_lbp(image).flatten()
        return np.hstack([hog_feat, lbp_feat]).reshape(1, -1).astype(np.float32)

    def _extract_hog_color(self, image: np.ndarray) -> np.ndarray:
        """Extract HOG + Color Histogram fused features"""
        hog_feat = self._extract_hog(image).flatten()
        color_feat = self._extract_color_histogram(image, bins=16)
        return np.hstack([hog_feat, color_feat]).reshape(1, -1).astype(np.float32)

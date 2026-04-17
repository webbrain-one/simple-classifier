"""Visualization Plotting Module"""
import matplotlib.pyplot as plt
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple

from config.settings import TEST_DIR, CLASS_NAMES, FEATURE_TYPES, SVM_KERNELS


def show_summary_data(results: Dict[str, Dict[str, int]]):
    """
    Display classification accuracy summary bar chart

    Args:
        results: {feature_method: {kernel: accuracy}} structure
    """
    feature_names = list(FEATURE_TYPES)
    kernel_labels = list(SVM_KERNELS)

    n_features = len(feature_names)
    n_kernels = len(kernel_labels)

    data = np.zeros((n_kernels, n_features))
    for i, kernel in enumerate(kernel_labels):
        for j, feature in enumerate(feature_names):
            data[i, j] = results.get(feature, {}).get(kernel, 0)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(n_features)
    bar_width = 0.2
    colors = ['b', 'r', 'g', 'y']

    for i, (kernel, color) in enumerate(zip(kernel_labels, colors[:n_kernels])):
        plt.bar(x + i * bar_width, data[i], bar_width, alpha=0.7, color=color, label=kernel)

    plt.xlabel('Feature Type')
    plt.ylabel('Accuracy (%)')
    plt.title('Classification Accuracy by Feature Type and Kernel')
    plt.xticks(x + bar_width * (n_kernels - 1) / 2, feature_names)
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.show()


def show_class_results(results: List[int], class_names: Tuple[str, ...] = None, title: str = ''):
    """
    Display class-wise classification results bar chart

    Args:
        results: Correct count per class
        class_names: Class names
        title: Chart title
    """
    class_names = class_names or CLASS_NAMES
    n_classes = len(class_names)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(n_classes)

    plt.bar(x, results[:n_classes], alpha=0.7, color='steelblue')
    plt.xlabel('Class')
    plt.ylabel('Correct Count')
    plt.title(title or 'Classification Results by Class')
    plt.xticks(x, class_names, rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def show_sample_images(test_dir: Path = None, class_names: Tuple[str, ...] = None, samples_per_class: int = 10):
    """
    Display test set sample images

    Args:
        test_dir: Test data directory
        class_names: Class names
        samples_per_class: Number of samples per class
    """
    test_dir = test_dir or TEST_DIR
    class_names = class_names or CLASS_NAMES

    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, samples_per_class, figsize=(samples_per_class * 1.5, n_classes * 1.5))

    for row, class_name in enumerate(class_names):
        class_dir = test_dir / class_name

        image_files = sorted([
            f for f in class_dir.iterdir()
            if f.suffix.lower() in ('.png', '.jpg', '.jpeg')
        ])[:samples_per_class]

        for col, image_path in enumerate(image_files):
            img = cv2.imread(str(image_path))
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[row, col].imshow(img_rgb)
            axes[row, col].axis('off')

            if col == 0:
                axes[row, col].set_ylabel(class_name, rotation=0, ha='right', va='center')

    plt.tight_layout()
    plt.show()

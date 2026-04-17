"""CIFAR-10 Dataset Download and Preprocessing Script"""
import os
import pickle
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

# Configuration
DATA_URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'
TRAIN_DIR = DATA_DIR / 'train_set'
TEST_DIR = DATA_DIR / 'test_set'

CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def download_cifar10():
    """Download CIFAR-10 dataset"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = RAW_DIR / 'cifar-10-python.tar.gz'

    if tar_path.exists():
        print(f'File already exists: {tar_path}')
        return tar_path

    print('Downloading CIFAR-10 dataset...')
    print(f'URL: {DATA_URL}')
    urlretrieve(DATA_URL, tar_path)
    print(f'Download complete: {tar_path}')
    return tar_path


def extract_cifar10(tar_path: Path):
    """Extract dataset"""
    extracted_dir = RAW_DIR / 'cifar-10-batches-py'

    if extracted_dir.exists():
        print(f'Already extracted: {extracted_dir}')
        return extracted_dir

    print('Extracting...')
    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall(RAW_DIR)
    print('Extraction complete')
    return extracted_dir


def load_batch(file_path: Path):
    """Load a single data batch"""
    with open(file_path, 'rb') as f:
        data = pickle.load(f, encoding='bytes')
    images = data[b'data']
    labels = data[b'labels']
    return images, labels


def save_images(images: np.ndarray, labels: list, output_dir: Path):
    """Save images to directory"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create class directories
    for class_name in CLASS_NAMES:
        (output_dir / class_name).mkdir(exist_ok=True)

    # Count per class
    counts = {name: 0 for name in CLASS_NAMES}

    for i, (img_data, label) in enumerate(zip(images, labels)):
        class_name = CLASS_NAMES[label]

        # Convert image format: (3072,) -> (32, 32, 3)
        img = img_data.reshape(3, 32, 32).transpose(1, 2, 0)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # Save image
        counts[class_name] += 1
        filename = f'{class_name} ({counts[class_name]}).png'
        cv2.imwrite(str(output_dir / class_name / filename), img_bgr)

        if (i + 1) % 1000 == 0:
            print(f'  Processed {i + 1}/{len(images)} images')

    # Print statistics
    print(f'\n{output_dir.name} statistics:')
    for name, count in counts.items():
        print(f'  {name}: {count}')
    print(f'  Total: {sum(counts.values())}')


def prepare_cifar10():
    """Prepare CIFAR-10 dataset"""
    # Download
    tar_path = download_cifar10()

    # Extract
    extracted_dir = extract_cifar10(tar_path)

    # Process training set
    print('\nProcessing training set...')
    train_images = []
    train_labels = []
    for i in range(1, 6):
        batch_path = extracted_dir / f'data_batch_{i}'
        images, labels = load_batch(batch_path)
        train_images.append(images)
        train_labels.extend(labels)

    train_images = np.vstack(train_images)
    save_images(train_images, train_labels, TRAIN_DIR)

    # Process test set
    print('\nProcessing test set...')
    test_images, test_labels = load_batch(extracted_dir / 'test_batch')
    save_images(test_images, test_labels, TEST_DIR)

    print('\nData preparation complete!')
    print(f'Training set: {TRAIN_DIR}')
    print(f'Test set: {TEST_DIR}')


if __name__ == '__main__':
    prepare_cifar10()

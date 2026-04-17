"""Image Classifier Main Entry"""
import argparse

from config.settings import FEATURE_TYPES, CLASSIFIER_TYPES, TRAIN_DIR, TEST_DIR
from src.classifier import ImageClassifier, run_pipeline
from src.database import DatabaseReader
from src.visualization import show_summary_data
from src.utils import create_experiment_id, parse_summary_results


def extract_features(feature_types: list = None, max_samples: int = None, max_features: int = 100000):
    """Extract features and build vocabulary"""
    feature_types = feature_types or FEATURE_TYPES

    for ft in feature_types:
        print(f'\n=== {ft.upper()} ===')
        clf = ImageClassifier(ft)

        features = clf.extract_features(
            TRAIN_DIR,
            max_samples=max_samples,
            max_features=max_features
        )
        clf.build_vocabulary(features)
        print('Vocabulary saved')


def train_models(
    feature_types: list = None,
    classifiers: list = None,
    max_samples: int = None,
    use_cache: bool = True
):
    """Train classification models"""
    feature_types = feature_types or FEATURE_TYPES
    classifiers = classifiers or CLASSIFIER_TYPES

    for ft in feature_types:
        print(f'\n=== {ft.upper()} ===')
        clf = ImageClassifier(ft)
        clf.train_all(TRAIN_DIR, classifiers=classifiers, max_samples=max_samples, use_cache=use_cache)


def classify_images(
    feature_types: list = None,
    classifiers: list = None,
    experiment_id: str = None,
    max_samples: int = None,
    use_cache: bool = True
):
    """Evaluate classifiers"""
    from config.settings import SVM_KERNELS

    feature_types = feature_types or FEATURE_TYPES
    classifiers = classifiers or CLASSIFIER_TYPES

    if experiment_id:
        print(f'Experiment ID: {experiment_id}')

    for ft in feature_types:
        print(f'\n=== {ft.upper()} ===')
        clf = ImageClassifier(ft)

        for clf_type in classifiers:
            if clf_type == 'svm':
                for kernel in SVM_KERNELS:
                    print(f'\n--- SVM-{kernel} ---')
                    correct, total = clf.evaluate(
                        TEST_DIR, clf_type, kernel, experiment_id,
                        max_samples=max_samples, use_cache=use_cache
                    )
                    acc = correct / total * 100 if total > 0 else 0
                    print(f'Accuracy: {correct}/{total} ({acc:.1f}%)')
            else:
                print(f'\n--- {clf_type.upper()} ---')
                correct, total = clf.evaluate(
                    TEST_DIR, clf_type, experiment_id=experiment_id,
                    max_samples=max_samples, use_cache=use_cache
                )
                acc = correct / total * 100 if total > 0 else 0
                print(f'Accuracy: {correct}/{total} ({acc:.1f}%)')


def visualize_results(experiment_id: str):
    """Visualize experiment results"""
    reader = DatabaseReader()
    summary = reader.get_summary(experiment_id)

    if not summary:
        print(f'No data found for experiment ID: {experiment_id}')
        return

    results = parse_summary_results(summary)
    show_summary_data(results)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Image Classifier')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # extract
    p_extract = subparsers.add_parser('extract', help='Extract features')
    p_extract.add_argument('-f', '--features', nargs='+', help='Feature types: fused, hog, lbp, sift')
    p_extract.add_argument('-m', '--max-samples', type=int, help='Max images per class')
    p_extract.add_argument('--max-features', type=int, default=100000, help='Max feature points')

    # train
    p_train = subparsers.add_parser('train', help='Train models')
    p_train.add_argument('-f', '--features', nargs='+', help='Feature types')
    p_train.add_argument('-m', '--max-samples', type=int, help='Max samples per class')
    p_train.add_argument('-c', '--classifiers', nargs='+', help='Classifier types')
    p_train.add_argument('--no-cache', action='store_true', help='Disable cache')

    # classify
    p_classify = subparsers.add_parser('classify', help='Classify images')
    p_classify.add_argument('-f', '--features', nargs='+', help='Feature types')
    p_classify.add_argument('-e', '--experiment-id', help='Experiment ID')
    p_classify.add_argument('-m', '--max-samples', type=int, help='Max samples per class')
    p_classify.add_argument('-c', '--classifiers', nargs='+', help='Classifier types')
    p_classify.add_argument('--no-cache', action='store_true', help='Disable cache')

    # visualize
    p_viz = subparsers.add_parser('visualize', help='Visualize results')
    p_viz.add_argument('experiment_id', help='Experiment ID')

    # all
    p_all = subparsers.add_parser('all', help='Run full pipeline')
    p_all.add_argument('-f', '--features', nargs='+', help='Feature types: fused, hog, lbp, sift')
    p_all.add_argument('-m', '--max-samples', type=int, help='Max samples per class')
    p_all.add_argument('--max-features', type=int, default=100000, help='Max feature points')
    p_all.add_argument('-c', '--classifiers', nargs='+', help='Classifier types')
    p_all.add_argument('--no-cache', action='store_true', help='Disable cache')
    p_all.add_argument('--save-to-db', action='store_true', help='Save results to database')
    p_all.add_argument('-e', '--experiment-id', help='Experiment ID')

    args = parser.parse_args()

    if args.command == 'extract':
        extract_features(
            feature_types=args.features,
            max_samples=args.max_samples,
            max_features=args.max_features
        )
    elif args.command == 'train':
        train_models(
            feature_types=args.features,
            max_samples=args.max_samples,
            classifiers=args.classifiers,
            use_cache=not args.no_cache
        )
    elif args.command == 'classify':
        classify_images(
            feature_types=args.features,
            experiment_id=args.experiment_id,
            max_samples=args.max_samples,
            classifiers=args.classifiers,
            use_cache=not args.no_cache
        )
    elif args.command == 'visualize':
        visualize_results(args.experiment_id)
    elif args.command == 'all':
        run_pipeline(
            feature_types=args.features,
            max_samples=args.max_samples,
            max_features=args.max_features,
            experiment_id=args.experiment_id,
            classifiers=args.classifiers,
            use_cache=not args.no_cache,
            save_to_db=args.save_to_db
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

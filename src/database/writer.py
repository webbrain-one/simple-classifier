"""Database Writer Module"""
from .base import DatabaseBase


class DatabaseWriter(DatabaseBase):
    """Database Writer"""

    def store_single(
        self,
        image_path: str,
        class_name: str,
        kernel: str,
        feature_method: str,
        correct: int,
        experiment_id: str
    ):
        """
        Store single classification result

        Args:
            image_path: Image path
            class_name: Class name
            kernel: Kernel type
            feature_method: Feature extraction method
            correct: Whether correctly classified (1/0)
            experiment_id: Experiment ID
        """
        with self._get_connection() as cur:
            sql = '''
                INSERT INTO result(picname, classify, mlmethod, feamethod, correct, unitag)
                VALUES(%s, %s, %s, %s, %s, %s)
            '''
            cur.execute(sql, (image_path, class_name, kernel, feature_method, correct, experiment_id))

    def store_total(
        self,
        class_name: str,
        kernel: str,
        feature_method: str,
        correct: int,
        total: int,
        experiment_id: str
    ):
        """
        Store classification summary results

        Args:
            class_name: Class name
            kernel: Kernel type
            feature_method: Feature extraction method
            correct: Number of correct predictions
            total: Total number
            experiment_id: Experiment ID
        """
        with self._get_connection() as cur:
            sql = '''
                INSERT INTO summary(classify, mlmethod, feamethod, correct, total, unitag)
                VALUES(%s, %s, %s, %s, %s, %s)
            '''
            cur.execute(sql, (class_name, kernel, feature_method, correct, total, experiment_id))

"""Database Reader Module"""
from typing import List, Dict

from .base import DatabaseBase


class DatabaseReader(DatabaseBase):
    """Database Reader"""

    def __init__(self, config: Dict = None):
        super().__init__(config)
        self._use_dict_cursor = True

    def get_summary(self, experiment_id: str) -> List[Dict]:
        """
        Query experiment summary results

        Args:
            experiment_id: Experiment ID

        Returns:
            Summary results list
        """
        with self._get_connection(dict_cursor=True) as cur:
            sql = 'SELECT * FROM summary WHERE unitag = %s'
            cur.execute(sql, (experiment_id,))
            return cur.fetchall()

    def get_results(self, experiment_id: str) -> List[Dict]:
        """
        Query experiment detailed results

        Args:
            experiment_id: Experiment ID

        Returns:
            Detailed results list
        """
        with self._get_connection(dict_cursor=True) as cur:
            sql = 'SELECT * FROM result WHERE unitag = %s'
            cur.execute(sql, (experiment_id,))
            return cur.fetchall()

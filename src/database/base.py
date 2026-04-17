"""Database Base Module"""
import pymysql
from contextlib import contextmanager
from typing import Dict

from config.settings import DATABASE_CONFIG


class DatabaseBase:
    """Database Base Class"""

    def __init__(self, config: Dict = None):
        self.config = config or DATABASE_CONFIG.copy()

    @contextmanager
    def _get_connection(self, dict_cursor: bool = False):
        """Get database connection context manager"""
        config = self.config.copy()
        if dict_cursor:
            config['cursorclass'] = pymysql.cursors.DictCursor

        conn = None
        cur = None
        try:
            conn = pymysql.connect(**config)
            cur = conn.cursor()
            yield cur
            conn.commit()
        except Exception as e:
            if conn:
                conn.rollback()
            raise e
        finally:
            if cur:
                cur.close()
            if conn:
                conn.close()

"""Utility Functions Module"""
import time
from typing import List, Dict

from config.settings import FEATURE_TYPES


def create_experiment_id() -> str:
    """Generate experiment ID"""
    return str(round(time.time() * 1000))


def parse_summary_results(summary_list: List[Dict]) -> Dict[str, Dict[str, int]]:
    """
    Parse summary results

    Args:
        summary_list: Database query result list

    Returns:
        {feature_method: {kernel: accuracy}} structure
    """
    results = {ft: {} for ft in FEATURE_TYPES}

    for r in summary_list:
        if r['classify'] != 'total':
            continue

        feature = r['feamethod']
        kernel = r['mlmethod']

        if feature in results and r['total'] > 0:
            accuracy = int(r['correct'] / r['total'] * 100)
            results[feature][kernel] = accuracy

    return results

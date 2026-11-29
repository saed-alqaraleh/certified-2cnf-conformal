"""Demonstrate certified pairwise exclusions on a two-label synthetic score."""
import argparse
import itertools
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import quadratic as q


def demo():
    # S(y) = y1 + y2 - 2*y1*y2; both single-label alternatives score 1.
    u = np.array([1., 1.])
    W = np.array([[0., -2.], [-2., 0.]])
    B = q.compute_all_clamped_roof_dual_bounds(u, W)
    cutoff = 1.
    unary = np.ones((2, 2), dtype=bool)
    pair = B >= cutoff
    for j in range(2):
        pair[j, j] = True
    sat, unary, pair = q.tarjan_2sat_closure(2, unary, pair)
    vectors = [y for y in itertools.product((0, 1), repeat=2)
               if q.check_2cnf_membership(y, unary, pair)]
    bits = q.count_2cnf_log2_volume(2, unary, pair)
    if not sat or vectors != [(0, 1), (1, 0)] or bits != 1.:
        raise ValueError('Synthetic demonstration mismatch')
    print('Certified 2-CNF: (y1 OR y2) AND (NOT y1 OR NOT y2)')
    print('Admissible vectors:', vectors)
    print('Set size: 2; log2 size: 1 bit')
    print('The union (1, 1) is excluded.')
    return vectors


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    demo()

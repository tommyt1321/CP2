r"""Checks two requirements of the grading system (report, Section 4.4).

1. The training, validation and test images are separate.
2. The graph links exactly those superpixels that touch each other.

Run from the project folder: python check_requirements_v1.py
The result is printed and saved in environment/data_audit/requirement_check_v1.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

import boundary_map_v1 as bm
import dataset_v1 as d
import region_adjacency_v1 as ra
import superpixels_v1 as sp

ROOT = Path(__file__).resolve().parent
IMAGES = 100            # first validation images in the order of their codes
BOUNDARY_WEIGHT = 2.0   # value of the main system


def check_splits(project):
    """Count codes, identical images and near-duplicate groups that occur in more than one split."""
    shared = {}
    names = list(d.COUNTS)
    for field in ('id_code', 'pixel_sha256', 'split_group_id'):
        values = {s: {row[field] for row in project['rows'][s]} for s in names}
        shared[field] = sum(len(values[a] & values[b]) for i, a in enumerate(names) for b in names[i + 1:])
    return shared


def touching_pairs(labels):
    """Pairs of superpixels that share a pixel side, found by moving each superpixel one pixel in four directions."""
    height, width = labels.shape
    pairs = set()
    for region in range(int(labels.max()) + 1):
        mask = labels == region
        around = torch.zeros_like(mask)
        around[1:, :] |= mask[:-1, :]
        around[:-1, :] |= mask[1:, :]
        around[:, 1:] |= mask[:, :-1]
        around[:, :-1] |= mask[:, 1:]
        for other in torch.unique(labels[around & ~mask]).tolist():
            pairs.add((min(region, other), max(region, other)))
    return pairs


def check_links(project, device):
    data = d.AptosDataset(project, 'validation')
    total = wrong = missing = 0
    for index in range(IMAGES):
        rgb = data[index]['rgb'].to(device)
        parts = bm.boundary_map(rgb, return_details=True)
        result = sp.segment_superpixels(parts['lab'], parts['boundary'][0], boundary_weight=BOUNDARY_WEIGHT)
        labels = torch.as_tensor(result['labels']).long().cpu()
        links = {tuple(pair) for pair in ra.build_region_graph(labels)['undirected_edges'].tolist()}
        expected = touching_pairs(labels)
        total += len(links)
        wrong += len(links - expected)
        missing += len(expected - links)
        print(f'\rImage {index + 1} of {IMAGES}', end='', flush=True)
    print()
    return {'images': IMAGES, 'links': total, 'links between regions that do not touch': wrong, 'missing links': missing}


def main():
    start = time.perf_counter()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    project = d.load_project(ROOT)
    shared = check_splits(project)
    print('SPLITS', 'PASS' if not any(shared.values()) else 'FAIL', '|', dict(d.COUNTS), '| in two splits:', shared)
    links = check_links(project, device)
    ok = links['links between regions that do not touch'] == links['missing links'] == 0
    print('LINKS', 'PASS' if ok else 'FAIL', '|', links)
    folder = ROOT / 'environment/data_audit/requirement_check_v1'
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = folder / f'requirement_check_{now:%Y%m%dT%H%M%SZ}.json'
    path.write_text(json.dumps({'created_utc': now.isoformat(), 'device': device, 'counts': d.COUNTS, 'values in two splits': shared, 'links': links,
                                'seconds': round(time.perf_counter() - start, 1)}, indent=2), encoding='utf-8')
    print('Saved:', path)


if __name__ == '__main__':
    main()

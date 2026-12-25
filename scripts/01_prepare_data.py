"""Task 1 CLI: Download CIFAR-10, perform data cleaning & deduplication, and save 80/20 split."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running directly even before editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from img_retrieval.config import load_config
from img_retrieval.data.dataset import prepare_cifar10_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, clean, deduplicate, and split CIFAR-10 into 80% gallery / 20% query."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML file (defaults to configs/config.yaml).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute dataset.npz and cleaning_report.json even if they already exist.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=None,
        help="Override stratified samples per class (default: 2000 -> 20,000 total).",
    )
    parser.add_argument(
        "--gallery-ratio",
        type=float,
        default=None,
        help="Override gallery split ratio (default: 0.8 -> 16,000 gallery / 4,000 query).",
    )
    parser.add_argument(
        "--min-std",
        type=float,
        default=None,
        help="Override minimum pixel std threshold for filtering blank/near-constant images.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    cfg = load_config(args.config)
    dataset_path, report_path, report = prepare_cifar10_dataset(
        config=cfg,
        force=args.force,
        samples_per_class=args.samples_per_class,
        gallery_ratio=args.gallery_ratio,
        min_std=args.min_std,
        seed=args.seed,
    )
    elapsed = time.perf_counter() - t0

    print("=" * 72)
    print("Task 1: CIFAR-10 Data Cleaning & Stratified Preparation Complete")
    print("=" * 72)
    print(f"Dataset file        : {dataset_path}")
    print(f"Cleaning report     : {report_path}")
    print(f"Raw images total    : {report['total_raw']} "
          f"(train={report['raw_train_count']}, test={report['raw_test_count']})")
    print(f"Invalid removed     : {report['invalid_shape_or_corrupt_removed']}")
    print(f"Low-var removed     : {report['low_variance_removed']} "
          f"(std < {report['min_std_threshold']})")
    print(f"Exact MD5 dupes     : {report['exact_duplicates_removed']} "
          f"(same-class={report['exact_duplicate_same_class']}, "
          f"cross-class={report['exact_duplicate_cross_class']})")
    print(f"Clean pool size     : {report['clean_pool_size']}")
    dhash_stats = report.get("dhash_stats", {})
    if dhash_stats:
        print(f"dHash collisions    : pool={dhash_stats.get('clean_pool_exact_dhash_collisions')}, "
              f"gallery-query={dhash_stats.get('gallery_query_exact_dhash_overlap')}")
    print(f"Sampled dataset     : {report['sampled_total']} "
          f"(gallery={report['gallery_size']}, query={report['query_size']})")
    leak = report.get("leakage_check", {})
    print(f"Leakage check       : passed={leak.get('passed')} "
          f"(overlap_ids={leak.get('overlapping_ids')}, "
          f"overlap_md5={leak.get('overlapping_md5_hashes')})")
    print(f"Elapsed time        : {elapsed:.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()

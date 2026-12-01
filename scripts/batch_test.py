"""Run the pipeline on a folder of images and save comparisons + a CSV summary.

Usage (from the project root):
    python scripts/batch_test.py --input samples --output results
    python scripts/batch_test.py --input samples --output results --method grabcut
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import visualization  # noqa: E402
from src.pipeline import analyze_image  # noqa: E402
from src.validation import ALLOWED_EXTENSIONS, ImageValidationError  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="samples", help="folder with test images")
    p.add_argument("--output", default="results", help="folder for comparison PNGs and results.csv")
    p.add_argument("--method", default="color_distance", choices=["color_distance", "grabcut"])
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--min-delta", type=float, default=12.0)
    args = p.parse_args()

    in_dir, out_dir = Path(args.input), Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(f for f in in_dir.iterdir() if f.suffix.lower() in ALLOWED_EXTENSIONS)
    if not images:
        sys.exit(f"No jpg/jpeg/png images found in '{in_dir}'.")

    rows = []
    for path in images:
        try:
            res = analyze_image(path.read_bytes(), path.name, args.max_side, args.method, args.min_delta)
        except ImageValidationError as exc:
            print(f"[SKIP] {path.name}: {exc}")
            continue
        fig = visualization.comparison_figure(res.original_bgr, res.processed_bgr, path.name)
        fig.savefig(out_dir / f"{path.stem}_comparison.png", dpi=130)
        r = res.report
        rows.append(
            {
                "file": r["filename"], "width": r["width"], "height": r["height"], "format": r["format"],
                "file_size_kb": r["file_size_kb"], "mean_brightness": r["mean_brightness_0_255"],
                "bbox_original_xywh": r["bbox_original_xywh"], "foreground_pct": r["foreground_pct"],
                "background_pct": r["background_pct"], "time_ms": r["processing_time_ms"],
                "warnings": " | ".join(r["warnings"]),
            }
        )
        print(f"[OK]   {path.name}: fg={r['foreground_pct']}% bbox={r['bbox_original_xywh']} {r['processing_time_ms']}ms")

    if rows:
        with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved {len(rows)} comparisons and results.csv to '{out_dir}'.")


if __name__ == "__main__":
    main()

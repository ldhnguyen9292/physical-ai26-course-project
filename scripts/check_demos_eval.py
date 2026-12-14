"""Check recorded Cup Stacking demos against the EVALUATION success criterion.

The state machine saves an episode when its own ``check_success`` passes
(blue cup within 5 cm of the pink cup in x and y, no height check). The
evaluation (``eval/cup_stacking_eval.py``) is stricter: the blue cup root must
be within 2 cm of the pink cup root in x and in y, and 8-10 cm higher. A demo
that the state machine kept can therefore still be a "failure" by the
evaluation's standard. This script finds those demos.

It reads only ``meta/info.json`` and the ``data/**/*.parquet`` shards of a
LeRobot v3 dataset (no simulator, no videos), so it runs in the general
environment or on any machine with ``pyarrow``:

    python scripts/check_demos_eval.py datasets/${HF_USER}/cup-stacking-v1
    python scripts/check_demos_eval.py <dataset> --csv demo_check.csv

For each episode it reports the offset blue - pink at the LAST frame, whether
the last frame passes the evaluation criterion, and the first frame (if any)
at which it passes (the evaluation ends an episode as soon as success is true).
Exit code: 0 if every episode passes at its last frame, 1 otherwise, 2 on error.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Same values as eval/cup_stacking_eval.py (EvalTerminationsCfg.success).
EVAL_XY_TOLERANCE = 0.02
EVAL_Z_RANGE = (0.08, 0.10)

BLUE_KEY = "object_position.blue_cup"
PINK_KEY = "object_position.pink_cup"


@dataclass
class EpisodeResult:
    episode_index: int
    num_frames: int
    dx: float
    dy: float
    dz: float
    passes_last: bool
    first_pass_frame: int | None  # frame_index of the first passing frame, None if never

    @property
    def status(self) -> str:
        if self.passes_last:
            return "PASS"
        if self.first_pass_frame is not None:
            return "PASS-THEN-LOST"
        return "FAIL"

    def reason(self, xy_tol: float, z_range: tuple[float, float]) -> str:
        if self.passes_last:
            return ""
        parts = []
        if abs(self.dx) > xy_tol:
            parts.append(f"|dx|={abs(self.dx) * 100:.1f}cm>{xy_tol * 100:.0f}")
        if abs(self.dy) > xy_tol:
            parts.append(f"|dy|={abs(self.dy) * 100:.1f}cm>{xy_tol * 100:.0f}")
        if self.dz < z_range[0]:
            parts.append(f"dz={self.dz * 100:.1f}cm<{z_range[0] * 100:.0f}")
        elif self.dz > z_range[1]:
            parts.append(f"dz={self.dz * 100:.1f}cm>{z_range[1] * 100:.0f}")
        return ", ".join(parts)


def passes(offset: np.ndarray, xy_tol: float, z_range: tuple[float, float]) -> np.ndarray:
    """Evaluation success for each row of an ``(N, 3)`` offset array (blue - pink)."""
    ok = np.all(np.abs(offset[:, :2]) <= xy_tol, axis=1)
    ok &= offset[:, 2] >= z_range[0]
    ok &= offset[:, 2] <= z_range[1]
    return ok


def _to_matrix(column: pa.ChunkedArray) -> np.ndarray:
    """A list<float> / fixed_size_list<float> column -> ``(N, 3)`` float64 array."""
    return np.asarray(column.to_pylist(), dtype=np.float64).reshape(-1, 3)


def check_dataset(root: Path, xy_tol: float, z_range: tuple[float, float]) -> list[EpisodeResult]:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise SystemExit(f"ERROR: {info_path} not found - is this a LeRobot dataset folder?")
    features = json.loads(info_path.read_text()).get("features", {})
    missing = [k for k in (BLUE_KEY, PINK_KEY) if k not in features]
    if missing:
        raise SystemExit(
            f"ERROR: dataset has no {missing} column(s). Record with --use_lerobot_recorder "
            "on the Cup Stacking task."
        )

    shards = sorted((root / "data").glob("**/*.parquet"))
    if not shards:
        raise SystemExit(f"ERROR: no parquet files under {root / 'data'}")
    columns = ["episode_index", "frame_index", BLUE_KEY, PINK_KEY]
    table = pa.concat_tables([pq.read_table(s, columns=columns) for s in shards])

    episodes = table.column("episode_index").to_numpy()
    frames = table.column("frame_index").to_numpy()
    offset = _to_matrix(table.column(BLUE_KEY)) - _to_matrix(table.column(PINK_KEY))
    ok = passes(offset, xy_tol, z_range)

    results = []
    for ep in np.unique(episodes):
        rows = np.flatnonzero(episodes == ep)
        rows = rows[np.argsort(frames[rows])]
        last = rows[-1]
        passing = rows[ok[rows]]
        results.append(
            EpisodeResult(
                episode_index=int(ep),
                num_frames=len(rows),
                dx=float(offset[last, 0]),
                dy=float(offset[last, 1]),
                dz=float(offset[last, 2]),
                passes_last=bool(ok[last]),
                first_pass_frame=int(frames[passing[0]]) if len(passing) else None,
            )
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", type=Path, help="LeRobot dataset folder, e.g. datasets/<HF_USER>/<repo_name>")
    parser.add_argument("--csv", type=Path, help="also write the per-episode results to this CSV file")
    parser.add_argument("--xy-tol", type=float, default=EVAL_XY_TOLERANCE, help="x/y tolerance in metres (default: eval's 0.02)")
    parser.add_argument("--z-min", type=float, default=EVAL_Z_RANGE[0], help="minimum height above the pink cup in metres (default 0.08)")
    parser.add_argument("--z-max", type=float, default=EVAL_Z_RANGE[1], help="maximum height above the pink cup in metres (default 0.10)")
    parser.add_argument("--all", action="store_true", help="list every episode, not only the failing ones")
    args = parser.parse_args(argv)

    z_range = (args.z_min, args.z_max)
    try:
        results = check_dataset(args.dataset, args.xy_tol, z_range)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2

    n = len(results)
    n_pass = sum(r.passes_last for r in results)
    n_lost = sum(r.status == "PASS-THEN-LOST" for r in results)
    n_fail = n - n_pass - n_lost
    fps = json.loads((args.dataset / "meta" / "info.json").read_text()).get("fps")

    print(f"Dataset : {args.dataset}")
    print(f"Criterion: |dx|,|dy| <= {args.xy_tol * 100:.1f} cm and {z_range[0] * 100:.1f} <= dz <= {z_range[1] * 100:.1f} cm (blue - pink, last frame)")
    print(f"Episodes: {n}   PASS: {n_pass}   PASS-THEN-LOST: {n_lost}   FAIL: {n_fail}   -> {100 * n_pass / max(n, 1):.1f}% pass the eval criterion")
    print()

    shown = results if args.all else [r for r in results if not r.passes_last]
    if shown:
        print(f"{'ep':>4} {'frames':>6} {'dx cm':>7} {'dy cm':>7} {'dz cm':>7}  {'status':<15} {'first pass':>10}  reason")
        for r in shown:
            first = "-" if r.first_pass_frame is None else (
                f"{r.first_pass_frame / fps:.1f}s" if fps else str(r.first_pass_frame)
            )
            print(
                f"{r.episode_index:>4} {r.num_frames:>6} {r.dx * 100:>7.2f} {r.dy * 100:>7.2f} {r.dz * 100:>7.2f}  "
                f"{r.status:<15} {first:>10}  {r.reason(args.xy_tol, z_range)}"
            )
    else:
        print("All episodes pass the evaluation criterion at their last frame.")

    if args.csv:
        with args.csv.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["episode_index", "num_frames", "dx_m", "dy_m", "dz_m", "status", "first_pass_frame"])
            for r in results:
                writer.writerow([r.episode_index, r.num_frames, f"{r.dx:.4f}", f"{r.dy:.4f}", f"{r.dz:.4f}", r.status,
                                 "" if r.first_pass_frame is None else r.first_pass_frame])
        print(f"\nWrote {args.csv}")

    return 0 if n_pass == n else 1


if __name__ == "__main__":
    sys.exit(main())

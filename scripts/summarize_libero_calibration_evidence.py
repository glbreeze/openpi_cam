"""Summarize completed LIBERO calibration interventions into JSON and Markdown."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

ROLLOUT_MODES = (
    "none",
    "intrinsics_both_identity",
    "intrinsics_both_random_episode",
    "intrinsics_both_random_query",
    "extrinsics_both_random_episode",
    "extrinsics_both_random_query",
    "calibration_all_random_episode",
    "calibration_all_random_query",
)
SUITES = ("libero_spatial", "libero_object")


def _latest_complete_summary(root: pathlib.Path, mode: str, suite: str) -> tuple[pathlib.Path, dict[str, Any]]:
    candidates = sorted(
        (root / mode / suite / "summary").glob("aggregate_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        data = json.loads(path.read_text())
        if int(data.get("total_episodes", 0)) >= 500 and int(data.get("total_errors", 0)) == 0:
            return path, data
    raise FileNotFoundError(f"No complete 500-episode result for {mode}/{suite}")


def _rollout_summary(root: pathlib.Path) -> dict[str, Any]:
    rows = []
    for mode in ROLLOUT_MODES:
        suite_results = {}
        total_successes = 0
        total_episodes = 0
        for suite in SUITES:
            path, data = _latest_complete_summary(root, mode, suite)
            successes = int(data["total_successes"])
            episodes = int(data["total_episodes"])
            suite_results[suite] = {
                "path": str(path),
                "successes": successes,
                "episodes": episodes,
                "success_rate": successes / episodes,
            }
            total_successes += successes
            total_episodes += episodes
        rows.append(
            {
                "mode": mode,
                "suites": suite_results,
                "successes": total_successes,
                "episodes": total_episodes,
                "success_rate": total_successes / total_episodes,
            }
        )

    clean_rate = next(row["success_rate"] for row in rows if row["mode"] == "none")
    for row in rows:
        row["delta_vs_clean_pp"] = 100.0 * (row["success_rate"] - clean_rate)
        row["drop_vs_clean_pp"] = 100.0 * (clean_rate - row["success_rate"])
    return {"clean_rate": clean_rate, "rows": rows}


def _latest_probe(root: pathlib.Path) -> tuple[pathlib.Path, dict[str, Any]] | None:
    paths = sorted(root.glob("paired_probe_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not paths:
        return None
    return paths[0], json.loads(paths[0].read_text())


def _probe_summary(root: pathlib.Path) -> dict[str, Any] | None:
    found = _latest_probe(root)
    if found is None:
        return None
    path, data = found
    conditions = data["aggregate"]["all"]["conditions"]
    rows = []
    for mode, metrics in conditions.items():
        rows.append(
            {
                "mode": mode,
                "action_to_diffusion_noise_ratio": metrics["action_to_diffusion_noise_ratio"]["mean"],
                "action_relative_rmse": metrics["action_relative_rmse"]["mean"],
                "fusion_relative_rmse": metrics["fusion_relative_rmse"]["mean"],
                "fusion_cosine": metrics["fusion_cosine"]["mean"],
                "ray_relative_rmse": metrics["ray_relative_rmse"]["mean"],
            }
        )
    return {"path": str(path), "num_samples": data["num_samples"], "rows": rows}


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Calibration evidence summary",
        "",
        "## Closed-loop success",
        "",
        "| condition | spatial | object | combined | delta vs clean |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in result["rollout"]["rows"]:
        spatial = row["suites"]["libero_spatial"]["success_rate"]
        object_rate = row["suites"]["libero_object"]["success_rate"]
        lines.append(
            f"| {row['mode']} | {100 * spatial:.1f}% | {100 * object_rate:.1f}% | "
            f"{100 * row['success_rate']:.1f}% | {row['delta_vs_clean_pp']:+.1f} pp |"
        )

    probe = result.get("fixed_noise_probe")
    if probe is not None:
        lines.extend(
            [
                "",
                "## Fixed-observation, fixed-noise sensitivity",
                "",
                "| condition | action / diffusion noise | action rel. RMSE | fusion rel. RMSE | fusion cosine | ray rel. RMSE |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        lines.extend(
            (
                f"| {row['mode']} | {row['action_to_diffusion_noise_ratio']:.3f} | "
                f"{row['action_relative_rmse']:.3f} | {row['fusion_relative_rmse']:.3f} | "
                f"{row['fusion_cosine']:.4f} | {row['ray_relative_rmse']:.3f} |"
            )
            for row in probe["rows"]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-root", type=pathlib.Path, required=True)
    parser.add_argument("--probe-root", type=pathlib.Path, required=True)
    parser.add_argument("--output-prefix", type=pathlib.Path, required=True)
    args = parser.parse_args()

    result = {
        "rollout": _rollout_summary(args.rollout_root),
        "fixed_noise_probe": _probe_summary(args.probe_root),
    }
    json_path = args.output_prefix.with_suffix(".json")
    markdown_path = args.output_prefix.with_suffix(".md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    markdown_path.write_text(_markdown(result))
    print(json_path)
    print(markdown_path)


if __name__ == "__main__":
    main()

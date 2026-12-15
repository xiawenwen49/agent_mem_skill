"""Read a CLBench rollout JSON or a viewer JSON.gz. Standard library only."""
import argparse
import gzip
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--issue", help="Print commands and observation previews for this ID")
    parser.add_argument("--run", type=int, default=0, help="Zero-based position in viewer bundle")
    args = parser.parse_args()
    opener = gzip.open if args.path.suffix == ".gz" else open
    with opener(args.path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("kind") == "viewer_artifact":
        agg = data["summary"]["aggregate"]
        print("aggregate score", agg.get("score"), "final mean gain", agg.get("final_cumulative_mean_gain"))
        data = data["run_traces"][args.run]["trace"]
    if not data:
        raise SystemExit("Selected trace is missing.")
    result = data.get("result") or {}
    print("status", data.get("status"), "score", result.get("score"),
          "success_rate", result.get("metrics", {}).get("success_rate"),
          "interactions", len(data["interactions"]))
    for row in data["instance_outcomes"]:
        meta = row.get("metadata") or {}
        print(row["instance_id"], "success", row["success"], "reward", row["reward"],
              "steps", meta.get("steps"), "status", meta.get("eval_status"))
    if args.issue:
        for turn in data["interactions"]:
            if turn["query"]["instance_id"] == args.issue:
                action = turn["response"]["action"]
                print("step", turn["step_number"], action.get("command") if isinstance(action, dict) else action)
                print("memory", turn["response"]["metadata"].get("retrieved_ids"))
                print(turn["observation"]["content"][:300])


if __name__ == "__main__":
    main()

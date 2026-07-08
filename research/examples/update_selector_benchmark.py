"""Calibrates and builds an updated selector matrix containing Plan A and Plan B sweep results."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
artifacts_dir = PROJECT_ROOT / "artifacts"
scratch_dir = PROJECT_ROOT / "scratch"


def main() -> None:
    # Load original benchmark matrix
    benchmark_path = artifacts_dir / "selector_product_benchmark.json"
    with open(benchmark_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Update Rotten Tomatoes with rank 32 results
    rt_path = scratch_dir / "rt_probe_rank32.json"
    if rt_path.exists():
        with open(rt_path, "r", encoding="utf-8") as f:
            rt_data = json.load(f)
        # rt_data["reports"][0]["metrics"]["validation"] -> accuracy
        # Find compressed row for rotten-tomatoes
        for row in data["rows"]:
            if row["dataset"] == "rotten-tomatoes" and row["method"] == "compressed-qwen-selector":
                # Get metrics
                metrics = rt_data["reports"][0]["metrics"]
                row["validation_top1"] = metrics["validation"]["accuracy"]
                # Dynamic key lookup for top_k accuracy
                val_topk_keys = [k for k in metrics["validation"].keys() if k.startswith("top_") and k.endswith("_accuracy")]
                row["validation_top3"] = metrics["validation"][val_topk_keys[0]] if val_topk_keys else 1.0
                row["test_top1"] = metrics["test"]["accuracy"]
                test_topk_keys = [k for k in metrics["test"].keys() if k.startswith("top_") and k.endswith("_accuracy")]
                row["test_top3"] = metrics["test"][test_topk_keys[0]] if test_topk_keys else 1.0
                row["peak_allocated_mb"] = rt_data["reports"][0]["peak"]["allocated_mb"]
                row["source"] = str(rt_path)
                print(f"Updated Rotten Tomatoes compressed: Val={row['validation_top1']:.4f}, Test={row['test_top1']:.4f}")

    # 2. Update DBpedia-14 with rank 32 results
    dbpedia_path = scratch_dir / "dbpedia_probe_rank32.json"
    if dbpedia_path.exists():
        with open(dbpedia_path, "r", encoding="utf-8") as f:
            dbpedia_data = json.load(f)
        for row in data["rows"]:
            if row["dataset"] == "dbpedia-14" and row["method"] == "compressed-qwen-selector":
                metrics = dbpedia_data["reports"][0]["metrics"]
                row["validation_top1"] = metrics["validation"]["accuracy"]
                val_topk_keys = [k for k in metrics["validation"].keys() if k.startswith("top_") and k.endswith("_accuracy")]
                row["validation_top3"] = metrics["validation"][val_topk_keys[0]] if val_topk_keys else 1.0
                row["test_top1"] = metrics["test"]["accuracy"]
                test_topk_keys = [k for k in metrics["test"].keys() if k.startswith("top_") and k.endswith("_accuracy")]
                row["test_top3"] = metrics["test"][test_topk_keys[0]] if test_topk_keys else 1.0
                row["peak_allocated_mb"] = dbpedia_data["reports"][0]["peak"]["allocated_mb"]
                row["source"] = str(dbpedia_path)
                print(f"Updated DBpedia-14 compressed: Val={row['validation_top1']:.4f}, Test={row['test_top1']:.4f}")

    # 3. Update Emotion with rank 32 results
    emotion_path = scratch_dir / "emotion_probe_rank32.json"
    if emotion_path.exists():
        with open(emotion_path, "r", encoding="utf-8") as f:
            emotion_data = json.load(f)
        for row in data["rows"]:
            if row["dataset"] == "emotion" and row["method"] == "compressed-qwen-selector":
                metrics = emotion_data["reports"][0]["metrics"]
                row["validation_top1"] = metrics["validation"]["accuracy"]
                val_topk_keys = [k for k in metrics["validation"].keys() if k.startswith("top_") and k.endswith("_accuracy")]
                row["validation_top3"] = metrics["validation"][val_topk_keys[0]] if val_topk_keys else 1.0
                row["test_top1"] = metrics["test"]["accuracy"]
                test_topk_keys = [k for k in metrics["test"].keys() if k.startswith("top_") and k.endswith("_accuracy")]
                row["test_top3"] = metrics["test"][test_topk_keys[0]] if test_topk_keys else 1.0
                row["peak_allocated_mb"] = emotion_data["reports"][0]["peak"]["allocated_mb"]
                row["source"] = str(emotion_path)
                print(f"Updated Emotion compressed: Val={row['validation_top1']:.4f}, Test={row['test_top1']:.4f}")

    # Save back the benchmark json
    with open(benchmark_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Successfully saved updated benchmark to {benchmark_path}")


if __name__ == "__main__":
    main()

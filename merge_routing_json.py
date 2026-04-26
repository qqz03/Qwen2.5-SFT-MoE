# merge_routing_json.py
import json
from pathlib import Path

TASK_FILES = {
    "arc_challenge": "/home/qianqz/Qwen-MoE/analysis_lmeval/all_models_lm_eval_routing_arc_challenge_local.json",
    "arc_easy":      "/home/qianqz/Qwen-MoE/analysis_lmeval/all_models_lm_eval_routing_arc_easy_local.json",
    "boolq":         "/home/qianqz/Qwen-MoE/analysis_lmeval/all_models_lm_eval_routing_boolq_local.json",
    "gsm8k":         "/home/qianqz/Qwen-MoE/analysis_lmeval/all_models_lm_eval_routing_gsm8k_local.json",
}

OUT_PATH = "/home/qianqz/Qwen-MoE/analysis_lmeval/all_models_merged.json"

merged = {"models": {}}

for task_key, fpath in TASK_FILES.items():
    with open(fpath, "r") as f:
        obj = json.load(f)
    for model_name, model_data in obj["models"].items():
        if model_name not in merged["models"]:
            merged["models"][model_name] = {"primary_metrics": {}, "routing": {}}
        merged["models"][model_name]["primary_metrics"].update(
            model_data.get("primary_metrics", {})
        )
        merged["models"][model_name]["routing"].update(
            model_data.get("routing", {})
        )

with open(OUT_PATH, "w") as f:
    json.dump(merged, f)

print(f"Merged JSON saved → {OUT_PATH}")
for model_name, data in merged["models"].items():
    tasks_with_routing = list(data["routing"].keys())
    print(f"  {model_name}: metrics={list(data['primary_metrics'].keys())}, "
          f"routing tasks={tasks_with_routing}")
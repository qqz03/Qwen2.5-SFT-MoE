# download_datasets.py
# When running on Windows, activate the conda environment first.
# conda activate <your_environment_name>
# python download_datasets.py

from huggingface_hub import snapshot_download
import os

# Dataset download root.
BASE_DIR = r"E:\Dataset"

# Datasets to download: (repo_id, subdirectory_name, config_name_or_None).
DATASETS = [
    ("openai/gsm8k",            "gsm8k",        None),
    ("meta-math/MetaMathQA",    "MetaMathQA",   None),
    ("allenai/ai2_arc",         "arc",          None),
    ("Open-Orca/SlimOrca",      "SlimOrca",     None),
    ("cais/mmlu",               "mmlu",         None),
    ("google/boolq", "boolq", None),
]

def download_all():
    for repo_id, folder_name, _ in DATASETS:
        local_dir = os.path.join(BASE_DIR, folder_name)
        os.makedirs(local_dir, exist_ok=True)
        print(f"\n{'='*60}")
        print(f"Downloading: {repo_id}")
        print(f"Saving to:   {local_dir}")
        print(f"{'='*60}")
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=local_dir,
                resume_download=True,
                ignore_patterns=["*.md", ".gitattributes", "*.py"],
            )
            print(f"[done] {repo_id} download completed")
        except Exception as e:
            print(f"[error] {repo_id} download failed: {e}")

if __name__ == "__main__":
    download_all()

from pathlib import Path
from huggingface_hub import hf_hub_download

MODELS_DIR = Path(__file__).parent.parent / "models"
SRC_DIR = Path(__file__).parent

def download_model(repo_id):
    if repo_id == "Mexes/danbooru-tag-taxonomy":
        download_danbooru_tag_taxonomy()
        return

    filenames: str = []
    if repo_id == "SmilingWolf/wd-eva02-large-tagger-v3":
        filenames = [
            "model.onnx", 
            "selected_tags.csv"
        ]
    elif repo_id == "Camais03/camie-tagger-v2":
        filenames = [
            "camie-tagger-v2.onnx", 
            "camie-tagger-v2-metadata.json"
        ]
    elif repo_id == "Redstonexs/kagami-24k":
        filenames = [
            "onnx/model_prob.onnx", 
            "selected_tags.csv"
        ]
    else:
        print("Unsupported repo id")
        return

    repo_name = repo_id.split("/")[-1]
    local_dir = MODELS_DIR / repo_name
    local_dir.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=local_dir,
        )
        print(f"{filename} is downloaded to {local_dir}")


def download_danbooru_tag_taxonomy():
    repo_id = "Mexes/danbooru-tag-taxonomy"
    filename = "tags.csv"
    repo_name = repo_id.split("/")[-1]
    local_dir = SRC_DIR / repo_name
    local_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
        local_dir=local_dir,
    )
    print(f"{filename} is downloaded to {local_dir}")


if __name__ == "__main__":
    repo_ids = [
        "SmilingWolf/wd-eva02-large-tagger-v3",
        "Camais03/camie-tagger-v2",
        "Redstonexs/kagami-24k",
        "Mexes/danbooru-tag-taxonomy"
    ]
    for repo_id in repo_ids:
        download_model(repo_id)

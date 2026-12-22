import json
import csv
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent.parent / "models"
SRC_DIR = Path(__file__).parent.parent

def classified_tags_init(repo_id):
    # Load target tags of models
    model_dir: str = ""
    target_tags: list[str] = []
    if repo_id == "SmilingWolf/wd-eva02-large-tagger-v3":
        model_dir = MODELS_DIR / repo_id.split("/")[-1]
        model_tags_file = model_dir / "selected_tags.csv"
        if not Path.exists(model_tags_file):
            from src.download import download_model
            download_model(repo_id)
        with open(model_tags_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                # Skip the first row
                if row[0] == "tag_id":
                    continue
                # Skip rating and character tags
                if int(row[2]) != 0:
                    continue
                target_tags.append(row[1])
    elif repo_id == "Camais03/camie-tagger-v2":
        model_dir = MODELS_DIR / repo_id.split("/")[-1]
        model_tags_file = model_dir / "camie-tagger-v2-metadata.json"
        if not Path.exists(model_tags_file):
            from src.download import download_model
            download_model(repo_id)
        with open(model_tags_file, mode="r", encoding="utf-8") as f:
            config = json.load(f)
            total_tags = int(config["dataset_info"]["total_tags"])
            mapping = config["dataset_info"]["tag_mapping"]
            idx_to_tag = mapping["idx_to_tag"]
            tag_to_category = mapping["tag_to_category"]
            names = [idx_to_tag[str(i)] for i in range(total_tags)]
            target_tags = [tag for tag in names if tag_to_category[tag] == "general"]
    elif repo_id == "Redstonexs/kagami-24k":
        model_dir = MODELS_DIR / repo_id.split("/")[-1]
        model_tags_file = model_dir / "selected_tags.csv"
        if not Path.exists(model_tags_file):
            from src.download import download_model
            download_model(repo_id)
        with open(model_tags_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                # Skip the first row
                if row[0] == "tag_id":
                    continue
                # kagami-24k tags are all general tags
                target_tags.append(row[1])
    else:
        print("Unsupported repo id")
        return

    # Load danbooru tags and subcategories
    danbooru_tags_csv = SRC_DIR / "danbooru-tag-taxonomy" / "tags.csv"
    if not Path.exists(danbooru_tags_csv):
        from src.download import download_danbooru_tag_taxonomy
        download_danbooru_tag_taxonomy()

    danbooru_tags: list[str] = []
    danbooru_tag_to_subcategory: dict[str, str] = {}
    default_subcategory: str = "unclassified"
    with open(danbooru_tags_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            # Skip the first row
            if row[1] == "danbooru_category":
                continue

            tags = [row[0]]
            tags.extend(row[8].split(","))
            danbooru_tags.extend(tags)
            subcategory = row[3]
            for tag in tags:
                danbooru_tag_to_subcategory[tag] = subcategory


    # Append tags to each subcategory
    subcategory_to_target_tags: dict[str, list[str]] = {}
    for tag in target_tags:
        subcategory = default_subcategory
        if tag in danbooru_tags:
            subcategory = danbooru_tag_to_subcategory[tag]

        if subcategory not in subcategory_to_target_tags.keys():
            subcategory_to_target_tags[subcategory] = []
        subcategory_to_target_tags[subcategory].append(tag)

    # Output the classified tags
    output_json = model_dir / "classified_tags.json"
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(subcategory_to_target_tags, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    repo_ids = [
        "SmilingWolf/wd-eva02-large-tagger-v3",
        "Camais03/camie-tagger-v2",
        "Redstonexs/kagami-24k"
    ]
    for repo_id in repo_ids:
        classified_tags_init(repo_id)

import json
from pathlib import Path

class TagClassifier:
    def __init__(self, repo_id: str, config_file: str):
        self.repo_id = repo_id
        self.tag_to_category: dict[str, str] = {}
        self.ban_list: list[str] = []
        self.category_order: list[str] = []
        self.max_tag_num: int = -1
        self.category_to_max_num: dict[str, int] = {}
        self.read_config_file(config_file)

    def read_config_file(self, config_file: str):
        if not Path(config_file).exists():
            raise FileNotFoundError(f"Config file {config_file} does not exist")

        categories, self.tag_to_category = self.load_classified_tags()
        
        config_dict: dict = {}
        with open(config_file, "r") as f:
            config_dict = json.load(f)

        self.ban_list = config_dict.get("ban_list", [])
        self.category_order = config_dict.get("category_order", [])
        # Remove wrong category names
        self.category_order = [category for category in self.category_order if category in categories]
        # Append absent categories to category order
        for category in categories:
            if category not in self.category_order: 
                self.category_order.append(category)
        self.max_tag_num = int(config_dict.get("max_tag_num", -1))
        self.max_tag_num = max(self.max_tag_num, -1)

        constraints = config_dict.get("constraints", {})
        self.category_to_max_num = {category: 0 for category in self.category_order}
        for category in self.category_order:
            if constraints.get(category) and constraints[category].get("max_num") is not None:
                self.category_to_max_num[category] = int(constraints[category]["max_num"])

    def load_classified_tags(self) -> tuple[list, dict]:
        repo_ids = [
            "SmilingWolf/wd-eva02-large-tagger-v3",
            "Camais03/camie-tagger-v2",
            "Redstonexs/kagami-24k"
        ]
        if self.repo_id not in repo_ids:
            raise ValueError(f"Invalid repo id: {self.repo_id}")

        model_dir = Path(__file__).parent.parent / "models" / self.repo_id.split("/")[-1]
        classified_tags_json = model_dir / "classified_tags.json"
        if not classified_tags_json.exists():
            from .tagger.classified_tags_init import classified_tags_init
            classified_tags_init(self.repo_id)

        load_dict = {}
        with open(classified_tags_json, "r") as f:
            load_dict = json.load(f)
        categories = [k for k, _ in load_dict.items()]
        load_dict_reverse = {category: category for category in categories}
        for category, tags in load_dict.items():
            load_dict_reverse.update({tag: category for tag in tags})
        return categories, load_dict_reverse

    def merge_tags(self, tags: list) -> list: 
        tags_num = len(tags)
        remove_indices = []
        for i in range(tags_num):
            for j in range(i + 1, tags_num):
                if tags[i] in tags[j]:
                    remove_indices.append(i)
                    break
        return [tag for i, tag in enumerate(tags) if i not in remove_indices]

    def classify_tags(self, tags: list) -> list:
        # Processing steps:
        # 1. ban tags
        # 2. shrink all tags
        # 3. merge tags of each category
        # 4. shrink tags of each category
        # 5. reorder tags

        # Step 1.
        tags = [tag for tag in tags if tag not in self.ban_list]

        # Step 2.
        if self.max_tag_num >= 0:
            tags = tags[:self.max_tag_num]

        category_to_tags: dict[str, list[str]] = {category: [] for category in self.category_order}
        for tag in tags:
            if self.tag_to_category.get(tag) is None:
                continue
            category = self.tag_to_category[tag]
            category_to_tags[category].append(tag)
        for category in self.category_order:
            # Step 3.
            category_to_tags[category] = self.merge_tags(category_to_tags[category])
            # Step 4.
            max_num = self.category_to_max_num[category]
            if max_num < 0:
                continue
            category_to_tags[category] = category_to_tags[category][:max_num]

        # Step 5.
        reordered_tags: list[str] = []
        for category in self.category_order:
            reordered_tags.extend(category_to_tags[category])

        return reordered_tags

if __name__ == "__main__":
    input_dir = Path(__file__).parent.parent / "image"
    if not input_dir.exists():
        exit(-1)

    from .tagger.wd_tagger import WdEva02LargeTaggerV3
    tagger = WdEva02LargeTaggerV3()
    image_paths, results = tagger.predict_dir(input_dir)

    config_file = Path(__file__).parent / "config" / "classifier.json"
    repo_id = "SmilingWolf/wd-eva02-large-tagger-v3"
    classifier = TagClassifier(repo_id, config_file)

    print(len(classifier.tag_to_category))
    print(classifier.ban_list)
    print(classifier.category_order)
    print(classifier.max_tag_num)
    print(classifier.category_to_max_num)


    image_path = image_paths[0]
    tags = results[0]

    print(image_path)    
    general_tags = tags[0]
    print(general_tags)
    general_tags = classifier.classify_tags(general_tags)
    print(general_tags)

    category_to_tags: dict[str, list[str]] = {category: [] for category in classifier.category_order}
    for tag in general_tags:
        if classifier.tag_to_category.get(tag) is None:
            continue
        category = classifier.tag_to_category[tag]
        category_to_tags[category].append(tag)
    for category, tags in category_to_tags.items():
        print(f"{category:13s}\t{tags}")

import re
import argparse
from pathlib import Path
from src.classifier import TagClassifier

# Usage:
# python main.py -i "DATASET NAME" -p "TRIGGER WORDS" -t 0.5
if __name__ == "__main__":
    default_classifier_config_file = Path("src") / "config" / "classifier.json"
    default_repo_id = "Redstonexs/kagami-24k"

    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input-dir", type=str, required=True, help="The input directory of images.")
    parser.add_argument("--repo-id", "--model", type=str, default=default_repo_id, help="The huggingface repo_id of the tagger")
    parser.add_argument("--config-file", type=str, default=default_classifier_config_file, help="The config file of classifier")
    parser.add_argument("-a", "--display", action="store_true", help="Show tags on the terminal but not write to files.")

    parser.add_argument("-p", "--prefix-tags", type=str, default="", help="Tags in front of the caption.")
    parser.add_argument("--suffix-tags", type=str, default="", help="Tags that appends to the caption.")

    parser.add_argument("-f", "--force-retag", action="store_true", help="Force tagger to tag again, ignore stored probs.")
    parser.add_argument("-t", "--general-th", type=float, default=0.5, help="The threshold of general tags.")
    parser.add_argument("--rating-th", type=float, default=1, help="The threshold of rating tags.")
    parser.add_argument("--character-th", type=float, default=1, help="The threshold of character tags.")
    parser.add_argument("--year-th", type=float, default=1, help="The threshold of year tags.")
    parser.add_argument("--copyright-th", type=float, default=1, help="The threshold of copyright tags.")
    parser.add_argument("--artist-th", type=float, default=1, help="The threshold of artist tags.")
    parser.add_argument("--meta-th", type=float, default=1, help="The threshold of meta tags.")

    args = parser.parse_args()

    repo_ids = [
        "SmilingWolf/wd-eva02-large-tagger-v3",
        "Camais03/camie-tagger-v2",
        "Redstonexs/kagami-24k"
    ]
    repo_id = args.repo_id
    if repo_id not in repo_ids:
        parser.error(f"Invalid repo id: {repo_id}")

    prefix_tags = [
        word.strip()
        for word in args.prefix_tags.split(",")
        if word.strip()
    ]
    suffix_tags = [
        word.strip()
        for word in args.suffix_tags.split(",")
        if word.strip()
    ]

    # Load tagger
    tagger = None
    if repo_id == "SmilingWolf/wd-eva02-large-tagger-v3":
        from src.tagger.wd_tagger import WdEva02LargeTaggerV3
        tagger = WdEva02LargeTaggerV3(
            force_retag=args.force_retag,
            rating_th=args.rating_th, 
            general_th=args.general_th, 
            character_th=args.character_th,
        )
    elif repo_id == "Camais03/camie-tagger-v2":
        from src.tagger.camie_tagger import CamieTaggerV2
        tagger = CamieTaggerV2(
            force_retag=args.force_retag,
            year_th=args.year_th,
            rating_th=args.rating_th, 
            general_th=args.general_th, 
            character_th=args.character_th,
            copyright_th=args.copyright_th,
            artist_th=args.artist_th,
            meta_th=args.meta_th
        )
    elif repo_id == "Redstonexs/kagami-24k":
        from src.tagger.kagami_tagger import Kagami24kTagger
        tagger = Kagami24kTagger(
            force_retag=args.force_retag,
            general_th=args.general_th
        )
    image_paths, results = tagger.predict_dir(args.input_dir)

    # Process tags of each image
    for image_path, tags in zip(image_paths, results):
        year_tags: list[str] = []
        rating_tags: list[str] = []
        general_tags: list[str] = []
        character_tags: list[str] = []
        copyright_tags: list[str] = []
        artist_tags: list[str] = []
        meta_tags: list[str] = []

        if repo_id == "SmilingWolf/wd-eva02-large-tagger-v3":
            rating_tags = tags[9]
            general_tags = tags[0]
            character_tags = tags[4]
        elif repo_id == "Camais03/camie-tagger-v2":
            year_tags = tags["year"]
            rating_tags = tags["rating"]
            general_tags = tags["general"]
            character_tags = tags["character"]
            copyright_tags = tags["copyright"]
            artist_tags = tags["artist"]
            meta_tags = tags["meta"]
        elif repo_id == "Redstonexs/kagami-24k":
            general_tags = tags[0]

        classifier = TagClassifier(repo_id, args.config_file)
        general_tags = classifier.classify_tags(general_tags)

        def _tag_normalize(tag: str) -> str:
            tag = tag.strip().lower()
            tag = re.sub(r"[^a-z0-9 _:;\-$^|><?,./!@#$%^&*()=+']", "", tag)
            tag = tag.replace("_", " ")
            return tag

        total_tags = prefix_tags + year_tags + rating_tags + copyright_tags + artist_tags + meta_tags + character_tags + general_tags + suffix_tags
        total_tags = [_tag_normalize(tag) for tag in total_tags]

        caption = ", ".join(total_tags)
        if args.display:
            print(f"{image_path}\n\t{caption}\n")
        else:
            tags_path = Path(image_path).with_suffix(".txt")
            tags_path.write_text(caption, encoding="utf-8")

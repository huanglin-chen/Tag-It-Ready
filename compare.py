import shutil
import argparse

from src.tagger.wd_tagger import WdEva02LargeTaggerV3
from src.tagger.camie_tagger import CamieTaggerV2
from src.tagger.kagami_tagger import Kagami24kTagger

# Usage:
# python compare.py --image image/1.jpg
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="The input image.")
    parser.add_argument("-t", "--general-th", type=float, default=0.5, help="The threshold of general tags.")
    parser.add_argument("--reverse", action="store_true", help="Show result from low to high prob")
    args = parser.parse_args()
    threshold = min(1, max(args.general_th, 0.01))

    titles: list[str] = []
    results: list[list[str]] = []
    # Add wd tagger to compare
    wd_tagger = WdEva02LargeTaggerV3(force_retag=True, save_probs=False, general_th=threshold)
    titles.append("wd-eva02-large-tagger-v3")
    wd_result = wd_tagger.predict_img(args.image)
    if wd_result is not None and len(wd_result) > 0:
        results.append(wd_result[0].get(0, []))
    else:
        results.append([])
    # Add camie tagger to compare
    camie_tagger = CamieTaggerV2(force_retag=True, save_probs=False, general_th=threshold)
    titles.append("camie-tagger-v2")
    camie_result = camie_tagger.predict_img(args.image)
    if camie_result is not None and len(camie_result) > 0:
        results.append(camie_result[0].get("general", []))
    else:
        results.append([])
    # Add kagami tagger to compare
    kagami_tagger = Kagami24kTagger(force_retag=True, save_probs=False, general_th=threshold)
    titles.append("kagami-24k")
    kagami_result = kagami_tagger.predict_img(args.image)
    if kagami_result is not None and len(kagami_result) > 0:
        results.append(kagami_result[0].get(0, []))
    else:
        results.append([])

    if args.reverse:
        results = [result[::-1] for result in results]


    # Calculate the cols and rows
    max_tag_num = max([len(result) for result in results], default = 0)
    max_tag_len = 2 + max(
        max([len(title) for title in titles], default = 0),
        max([max([len(tag) for tag in result], default = 0) for result in results], default = 0)
    )
    sep_len = min(max_tag_len * len(results), shutil.get_terminal_size().columns)

    # Display
    # Settings
    if args.reverse:
        print(f"Threshold = {threshold}, probability ↑")
    else:
        print(f"Threshold = {threshold}, probability ↓")
    print("=" * sep_len)
    # Titles
    for title in titles:
        print(f"{title:{max_tag_len}s}", end="")
    print()
    print("-" * sep_len)
    # Tags
    placeholder = " " * max_tag_len
    for i in range(max_tag_num):
        for result in results:
            if i < len(result):
                print(f"{result[i]:{max_tag_len}s}", end="")    
            else:
                print(f"{placeholder}", end="")
        print()
    print("-" * sep_len)
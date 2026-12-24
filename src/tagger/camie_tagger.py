import gc
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import onnxruntime as ort
ort.set_default_logger_severity(3)
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from .image_dataset import ImageDataset

class CamieTaggerV2:
    def __init__(
        self,
        use_gpu_if_avail: bool = True, 
        save_probs: bool = True,
        batch_size: int = 8, 
        force_retag: bool = False,
        year_th: float = 1,
        rating_th: float = 1, 
        general_th: float = 0.5, 
        character_th: float = 1,
        copyright_th: float = 1,
        artist_th: float = 1,
        meta_th: float = 1,
    ):
        MODEL_DIR = Path(__file__).parent.parent.parent / "models" / "camie-tagger-v2"
        self.TAG_FILE = MODEL_DIR / "camie-tagger-v2-metadata.json"
        self.MODEL_FILE = MODEL_DIR / "camie-tagger-v2.onnx"
        if not (self.TAG_FILE.exists() and self.MODEL_FILE.exists()):
            from src.download import download_model
            download_model("Camais03/camie-tagger-v2")
        
        use_gpu = (
            use_gpu_if_avail and 
            torch.cuda.is_available() and 
            "CUDAExecutionProvider" in ort.get_available_providers()
        )
        if use_gpu_if_avail and not use_gpu:
            print("GPU is not available while use_gpu_if_avail == True")
        self.providers = ["CUDAExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]

        self.save_probs = save_probs
        self.batch_size = batch_size
        self.force_retag = force_retag
        self.year_th = year_th
        self.rating_th = rating_th
        self.general_th = general_th
        self.character_th = character_th
        self.copyright_th = copyright_th
        self.artist_th = artist_th
        self.meta_th = meta_th

        self.ort_session = None
        self.tags = {"name": None, "category": None}
        self.load_tags()

    def load_tags(self):
        self.tags["name"] = []
        self.tags["category"] = []
        with open(self.TAG_FILE, mode="r", encoding="utf-8") as f:
            config = json.load(f)
            total_tags = int(config["dataset_info"]["total_tags"])
            mapping = config["dataset_info"]["tag_mapping"]
            idx_to_tag = mapping["idx_to_tag"]
            tag_to_category = mapping["tag_to_category"]

            names = [idx_to_tag[str(i)] for i in range(total_tags)]
            self.tags["name"] = np.array(names)
            self.tags["category"] = np.array([tag_to_category[name] for name in names])

    def load_model(self):
        if self.ort_session:
            return
        self.ort_session = ort.InferenceSession(self.MODEL_FILE, providers=self.providers)

    def release_model(self):
        self.ort_session = None
        if self.providers == ["CUDAExecutionProvider"]:
            torch.cuda.empty_cache()
        gc.collect()

    def predict_dir(self, input_dir: str | Path):
        input_dir = Path(input_dir)
        if not input_dir.is_dir():
            raise NotADirectoryError(f"Directory not found: {input_dir}")
        image_paths = []
        probs = []
        npz_path = input_dir / "tag_probs.npz"
        if npz_path.exists() and not self.force_retag:
            print("tag_probs.npz found, skip processing and tagging.")
            with np.load(npz_path) as data:
                image_paths = data["image_paths"].tolist()
                probs = data["probs"]
        else:
            if npz_path.exists() and self.force_retag:
                print("tag_probs.npz found while force_retag == True, start tagging")
            dataloader = DataLoader(
                ImageDataset(input_dir, self.preprocess), 
                batch_size=self.batch_size, 
                num_workers=2, 
                collate_fn=self.safe_collate_fn, 
                pin_memory=True, 
                shuffle=False, 
                prefetch_factor=4
            )
            self.load_model()
            input_name = self.ort_session.get_inputs()[0].name
            try:
                for batch_images, batch_paths in tqdm(dataloader, desc="Tagging"):
                    if not batch_paths:
                        continue
                    image_paths.extend(batch_paths)
                    outputs = self.ort_session.run(None, {input_name: batch_images.numpy()})
                    # outputs[0] = initial_predictions, 
                    # outputs[1] = refined_predictions, 
                    # outputs[2] = selected_candidates
                    logits = outputs[0] if len(outputs) < 2 else outputs[1]
                    probs.append(1.0 / (1.0 + np.exp(-logits)))
            finally:
                self.release_model()
            if not probs:
                raise ValueError(f"No valid images found: {input_dir}")
            # [len(image_paths), len(self.tags["name"])]
            probs = np.concatenate(probs, axis=0)
            if self.save_probs:
                np.savez(npz_path, image_paths=np.array(image_paths), probs=probs)
        results = self._probs_to_tags(probs)

        return image_paths, results

    def predict_img(self, image_path: str | Path):
        probs = []
        image = None
        try:
            image = np.fromfile(image_path, dtype=np.uint8)
            image = cv2.imdecode(image, cv2.IMREAD_COLOR)
        except (OSError, ValueError, cv2.error) as e:
            print(f"Failed to read: {image_path} ({e})")
            return 
        if image is None:
            print(f"Cannot decode: {image_path}")
            return
        image = self.preprocess(image)

        self.load_model()
        input_name = self.ort_session.get_inputs()[0].name
        try:
            outputs = self.ort_session.run(None, {input_name: image.unsqueeze(0).numpy()})
            # outputs[0] = initial_predictions, 
            # outputs[1] = refined_predictions, 
            # outputs[2] = selected_candidates
            logits = outputs[0] if len(outputs) < 2 else outputs[1]
            probs = 1.0 / (1.0 + np.exp(-logits))
        finally:
            self.release_model()

        results = self._probs_to_tags(probs)
        return results

    def _probs_to_tags(self, probs):
        categories = self.tags["category"]
        mask = (
            ((probs >= self.year_th) & (categories == "year"))
            | ((probs >= self.rating_th) & (categories == "rating"))
            | ((probs >= self.general_th) & (categories == "general"))
            | ((probs >= self.character_th) & (categories == "character"))
            | ((probs >= self.copyright_th) & (categories == "copyright"))
            | ((probs >= self.artist_th) & (categories == "artist"))
            | ((probs >= self.meta_th) & (categories == "meta"))
        )
        results = []
        category_names = ["year", "rating", "general", "character", "copyright", "artist", "meta"]
        for image_probs, image_mask in zip(probs, mask):
            tag_ids = np.flatnonzero(image_mask)
            tag_ids = tag_ids[np.argsort(-image_probs[tag_ids], kind="stable")]

            result = {name: [] for name in category_names}
            for tag_id in tag_ids:
                category = str(categories[tag_id])
                result[category].append(str(self.tags["name"][tag_id]))
            results.append(result)
        return results

    @staticmethod
    def preprocess(image: np.ndarray):
        image_size = 512
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)

        width, height = image.size
        aspect_ratio = width / height
        if aspect_ratio > 1:
            new_width = image_size
            new_height = int(new_width / aspect_ratio)
        else:
            new_height = image_size
            new_width = int(new_height * aspect_ratio)
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        pad_color = (124, 116, 104)
        new_image = Image.new('RGB', (image_size, image_size), pad_color)
        paste_x = (image_size - new_width) // 2
        paste_y = (image_size - new_height) // 2
        new_image.paste(image, (paste_x, paste_y))

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])
        new_image = transform(new_image)
        return new_image

    @staticmethod
    def safe_collate_fn(batch):
        batch = [item for item in batch if item[0] is not None]
        if not batch:
            return torch.Tensor(), []
        return torch.utils.data.dataloader.default_collate(batch)

if __name__ == "__main__":
    input_dir = Path(__file__).parent.parent.parent / "image"
    if not input_dir.exists():
        exit(-1)
    tagger = CamieTaggerV2()
    image_paths, results = tagger.predict_dir(input_dir)
    for i in range(min(len(image_paths), 10)):
        print(image_paths[i])
        print(results[i])
        print()
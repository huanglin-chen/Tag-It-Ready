import gc
import csv
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
import onnxruntime as ort
ort.set_default_logger_severity(3)
import torch
from torch.utils.data import DataLoader

from .image_dataset import ImageDataset

class WdEva02LargeTaggerV3:
    def __init__(
        self, 
        use_gpu_if_avail: bool = True, 
        save_probs: bool = True,
        batch_size: int = 8, 
        force_retag: bool = False,
        rating_th: float = 1, 
        general_th: float = 0.5, 
        character_th: float = 1,
    ):
        MODEL_DIR = Path(__file__).parent.parent.parent / "models" / "wd-eva02-large-tagger-v3"
        self.TAG_FILE = MODEL_DIR / "selected_tags.csv"
        self.MODEL_FILE = MODEL_DIR / "model.onnx"
        if not (self.TAG_FILE.exists() and self.MODEL_FILE.exists()):
            from src.download import download_model
            download_model("SmilingWolf/wd-eva02-large-tagger-v3")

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
        self.rating_th = rating_th
        self.general_th = general_th
        self.character_th = character_th

        self.ort_session = None
        self.tags = {"name": None, "category": None}
        self.load_tags()

    def load_tags(self):
        self.tags["name"] = []
        self.tags["category"] = []
        with open(self.TAG_FILE, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.tags["name"].append(row["name"])
                self.tags["category"].append(int(row["category"]))
        self.tags["name"] = np.array(self.tags["name"])
        self.tags["category"] = np.array(self.tags["category"])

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
                    probs.append(self.ort_session.run(None, {input_name: batch_images.numpy()})[0])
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
            probs = self.ort_session.run(None, {input_name: image[np.newaxis, ...]})[0]
        finally:
            self.release_model()
        results = self._probs_to_tags(probs)

        return results

    def _probs_to_tags(self, probs):
        categories = self.tags["category"]
        mask = (
            ((probs > self.rating_th) & (categories == 9))
            | ((probs > self.general_th) & (categories == 0))
            | ((probs > self.character_th) & (categories == 4))
        )

        results = []
        for image_probs, image_mask in zip(probs, mask):
            tag_ids = np.flatnonzero(image_mask)
            tag_ids = tag_ids[np.argsort(-image_probs[tag_ids], kind="stable")]

            result = {9: [], 0: [], 4: []}
            for tag_id in tag_ids:
                category = int(categories[tag_id])
                result[category].append(str(self.tags["name"][tag_id]))
            results.append(result)
        return results

    @staticmethod
    def preprocess(image):
        height, width = image.shape[:2]
        size = max(height, width)
        top = (size - height) // 2
        left = (size - width) // 2
        image = cv2.copyMakeBorder(
            image,
            top, size - height - top,
            left, size - width - left,
            borderType=cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )
        if size != 448:
            image = cv2.resize(image, (448, 448), interpolation=cv2.INTER_CUBIC)
        image = image.astype(np.float32)
        return image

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
    tagger = WdEva02LargeTaggerV3()
    image_paths, results = tagger.predict_dir(input_dir)
    for i in range(min(len(image_paths), 10)):
        print(image_paths[i])
        print(results[i])
        print()

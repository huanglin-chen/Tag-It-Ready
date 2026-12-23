import os
import cv2
import numpy as np
from natsort import natsorted
from torch.utils.data import Dataset
import base64
import mimetypes
from pathlib import Path

class ImageDataset(Dataset):
    def __init__(self, input_dir: str, preprocess=None):
        self.input_dir = input_dir
        self.preprocess = preprocess

        self.image_paths = []
        self.fetch_image_paths()

    def fetch_image_paths(self):
        extensions = (".png", ".jpg", ".jpeg", ".webp")
        for root, _, files in os.walk(self.input_dir):
            files = natsorted(files)
            for file in files:
                if file.lower().endswith(extensions):
                    self.image_paths.append(os.path.join(root, file))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]

        try:
            image = np.fromfile(image_path, dtype=np.uint8)
            image = cv2.imdecode(image, cv2.IMREAD_COLOR)
        except (OSError, ValueError, cv2.error) as e:
            print(f"Failed to read: {image_path} ({e})")
            return None, image_path

        if image is None:
            print(f"Cannot decode: {image_path}")
            return None, image_path
        
        if self.preprocess is not None:
            image = self.preprocess(image)

        return image, image_path

class ImageDatasetB64(Dataset):
    def __init__(self, input_dir: str):
        self.input_dir = input_dir

        self.image_paths = []
        self.fetch_image_paths()

    def fetch_image_paths(self):
        extensions = (".png", ".jpg", ".jpeg", ".webp")
        for root, _, files in os.walk(self.input_dir):
            files = natsorted(files)
            for file in files:
                if file.lower().endswith(extensions):
                    self.image_paths.append(os.path.join(root, file))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        mime_type, _ = mimetypes.guess_type(image_path)
        if not mime_type or not mime_type.startswith("image/"):
            print(f"Unsupported image: {image_path}")
            return None, image_path
        try:
            image_data = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")
            image_url = f"data:{mime_type};base64,{image_data}"
        except Exception as e:
            print(f"Failed to read: {image_path} ({e})")
            return None, image_path

        return image_url, image_path
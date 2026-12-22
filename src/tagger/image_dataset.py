import os
import cv2
import numpy as np
from natsort import natsorted
from torch.utils.data import Dataset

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
        img_path = self.image_paths[idx]

        try:
            image = np.fromfile(img_path, dtype=np.uint8)
            image = cv2.imdecode(image, cv2.IMREAD_COLOR)
        except (OSError, ValueError, cv2.error) as e:
            print(f"Failed to read: {img_path} ({e})")
            return None, img_path

        if image is None:
            print(f"Cannot decode: {img_path}")
            return None, img_path
        
        if self.preprocess is not None:
            image = self.preprocess(image)

        return image, img_path
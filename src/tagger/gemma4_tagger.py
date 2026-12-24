import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import base64
import mimetypes

from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from openai import OpenAI

from .image_dataset import ImageDatasetB64

class Gemma4Tagger:
    def __init__(
        self,
        batch_size: int = 4, 
        system_prompt_override: str | None = None,
        user_prompt: str = "Describe this image.",
        max_tokens: int = 512,
    ):
        self.MODEL = "gemma-4-12b-it-qat-q4_0"

        PROMPT_FILE = Path(__file__).parent.parent / "config" / "default_system_prompt.txt"
        self.system_prompt = ""
        if system_prompt_override or not PROMPT_FILE.exists():
            self.system_prompt = system_prompt_override
        else:
            with open(PROMPT_FILE, "r", encoding="utf-8") as f:
                lines = f.readlines()
                self.system_prompt = "".join(lines)

        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.user_prompt = user_prompt
        self.client: OpenAI = None
        self.create_client()

        model_ids = [model.id for model in self.client.models.list().data]
        if self.MODEL not in model_ids:
            raise ValueError(f"{self.MODEL} is not available. Available models: {model_ids}")

    def create_client(self):
        if self.client:
            return
        self.client = OpenAI(
            base_url=os.getenv("LLAMA_BASE_URL", "http://localhost:9931/v1"),
            api_key=os.getenv("LLAMA_API_KEY", "sk-no-key-required"),
            timeout=300,
        )

    def compose_messages(self, image_url: str):
        return [
            {
                "role": "system",
                "content": self.system_prompt,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": self.user_prompt,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url,
                        },
                    },
                ],
            },
        ]

    def predict_dir(self, input_dir: str | Path):
        input_dir = Path(input_dir)
        if not input_dir.is_dir():
            raise NotADirectoryError(f"Directory not found: {input_dir}")

        dataloader = DataLoader(
            ImageDatasetB64(input_dir), 
            batch_size=self.batch_size, 
            num_workers=2, 
            collate_fn=self.safe_collate_fn, 
            pin_memory=True, 
            shuffle=False, 
            prefetch_factor=4
        )
        self.create_client()

        results = []
        image_paths = []
        with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            for batch_image_urls, batch_paths in tqdm(dataloader, desc="Tagging"):
                if not batch_paths:
                    continue
                batch_results = list(executor.map(
                    lambda image_url: self.client.chat.completions.create(
                        model=self.MODEL,
                        messages=self.compose_messages(image_url),
                        max_tokens=self.max_tokens
                    ).choices[0].message.content.strip(),
                    batch_image_urls
                ))
                results.extend(batch_results)
                image_paths.extend(batch_paths)

        return image_paths, results

    def predict_img(self, image_path: str | Path):
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        mime_type, _ = mimetypes.guess_type(image_path)
        if not mime_type or not mime_type.startswith("image/"):
            print(f"Unsupported image: {image_path}")
            return None
        try:
            image_data = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")
            image_url = f"data:{mime_type};base64,{image_data}"
        except Exception as e:
            print(f"Failed to read: {image_path} ({e})")
            return None

        self.create_client()
        result = self.client.chat.completions.create(
            model=self.MODEL,
            messages=self.compose_messages(image_url),
            max_tokens=self.max_tokens
        ).choices[0].message.content.strip()

        return [result]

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
    tagger = Gemma4Tagger()
    image_paths, results = tagger.predict_dir(input_dir)
    for i in range(min(len(image_paths), 10)):
        print(image_paths[i])
        print(results[i])
        print()
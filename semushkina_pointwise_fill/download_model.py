"""Download only the exact pinned model revision to the project directory."""
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
snapshot_download('Qwen/Qwen3-Reranker-0.6B',
    revision='e61197ed45024b0ed8a2d74b80b4d909f1255473',
    local_dir=ROOT / 'work/model',
    allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', 'README.md'],
    max_workers=2)

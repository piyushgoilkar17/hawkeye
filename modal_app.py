"""Modal deployment definition for HawkEye.

Deploy with:
    pip install modal
    modal setup
    modal deploy modal_app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT_DIR = Path(__file__).resolve().parent

app = modal.App("hawkeye")
volume = modal.Volume.from_name("hawkeye-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "transformers>=4.38.0",
        "pillow>=10.0.0",
        "numpy>=1.24.0",
        "chromadb>=0.5.0",
        "tqdm>=4.66.0",
        "fastapi[standard]>=0.110.0",
        "uvicorn>=0.28.0",
        "python-multipart>=0.0.9",
        "httpx>=0.27.0",
    )
    .run_commands(
        'python -c "from transformers import CLIPModel, CLIPProcessor; '
        "CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32', cache_dir='/app/data/hf_cache'); "
        "CLIPModel.from_pretrained('openai/clip-vit-base-patch32', cache_dir='/app/data/hf_cache')\""
    )
    .env(
        {
            "PYTHONPATH": "/app/src",
            "HAWKEYE_RAW_DIR": "/vol/raw",
            "HAWKEYE_FRAMES_DIR": "/vol/frames",
            "HAWKEYE_CLIPS_DIR": "/vol/clips",
            "HAWKEYE_CHROMA_DIR": "/vol/chroma_db",
        }
    )
    .add_local_dir(ROOT_DIR / "src", remote_path="/app/src")
    .add_local_dir(ROOT_DIR / "app", remote_path="/app/app")
)


@app.function(
    image=image,
    volumes={"/vol": volume},
    cpu=2.0,
    memory=4096,
    # Switch to `gpu="T4"` (and remove the CPU wheel `extra_index_url` above) for faster indexing.
    max_containers=1,
    scaledown_window=300,
    timeout=600,
)
@modal.asgi_app()
def entrypoint():
    """Mount persistent Modal Volume storage and return the HawkEye FastAPI app."""
    os.chdir("/app")

    from hawkeye.api import app as fastapi_app
    from hawkeye.api import register_storage_hook

    register_storage_hook(lambda _reason: volume.commit())
    return fastapi_app

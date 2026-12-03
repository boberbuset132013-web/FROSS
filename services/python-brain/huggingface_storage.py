"""Optional Hugging Face Hub storage for the original FROSS model and datasets.

Set HF_TOKEN (or HUGGINGFACE_HUB_TOKEN) and FROSS_HF_MODEL_REPO /
FROSS_HF_DATASET_REPO on the Python Brain service. Repositories are created
private by default. The Hub is storage/versioning, not a replacement LLM.
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any

MAX_CHECKPOINT_BYTES = 90 * 1024 * 1024
MIN_CHECKPOINT_BYTES = 1_000_000


def _token() -> str:
    return (
        os.environ.get("HF_TOKEN", "")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN", "")
        or os.environ.get("FROSS_HF_TOKEN", "")
    ).strip()


def _repo_id(variable: str) -> str:
    value = os.environ.get(variable, "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value):
        return ""
    return value


def download_checkpoint(destination: str | Path, *, min_steps: int = 100000) -> str | None:
    """Download and atomically stage a compatible Brain 1.6 checkpoint from Hub."""
    repo_id = _repo_id("FROSS_HF_MODEL_REPO")
    if not repo_id:
        return None
    from huggingface_hub import hf_hub_download
    import torch

    token = _token() or None
    cached = Path(hf_hub_download(
        repo_id=repo_id,
        filename=os.environ.get("FROSS_HF_MODEL_FILENAME", "fross-transformer.pt"),
        repo_type="model",
        token=token,
        revision=os.environ.get("FROSS_HF_MODEL_REVISION", "main"),
    ))
    size = cached.stat().st_size
    if size < MIN_CHECKPOINT_BYTES or size > MAX_CHECKPOINT_BYTES:
        raise ValueError("Hugging Face checkpoint size is outside the accepted limit.")
    checkpoint = torch.load(cached, map_location="cpu", weights_only=True)
    metrics = checkpoint.get("metrics") if isinstance(checkpoint, dict) else None
    config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if not isinstance(metrics, dict) or not isinstance(config, dict):
        raise ValueError("Hugging Face file is not a FROSS checkpoint with metadata.")
    if checkpoint.get("version") != "FROSS Transformer 1.6" or int(checkpoint.get("format_version", 0)) != 3:
        raise ValueError("Hugging Face checkpoint version or format is incompatible.")
    if int(metrics.get("training_steps", 0)) < int(min_steps):
        raise ValueError("Hugging Face checkpoint has not reached the required training steps.")
    if (
        int(metrics.get("vocab_size", 0)) != 8000
        or metrics.get("vocab_target_reached") is not True
        or int(config.get("block_size", 0)) != 4096
        or int(config.get("n_layer", 0)) != 18
        or int(config.get("n_head", 0)) != 8
        or int(config.get("n_embd", 0)) != 520
    ):
        raise ValueError("Hugging Face checkpoint does not match the FROSS Brain 1.6 profile.")

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".huggingface-part")
    try:
        shutil.copyfile(cached, partial)
        with partial.open("rb+") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return "huggingface:" + repo_id


def upload_checkpoint(path: str | Path) -> str | None:
    """Mirror a validated checkpoint to a private Hugging Face model repository."""
    repo_id = _repo_id("FROSS_HF_MODEL_REPO")
    token = _token()
    if not repo_id or not token:
        return None
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=os.environ.get("FROSS_HF_MODEL_FILENAME", "fross-transformer.pt"),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Publish verified FROSS Brain 1.6 checkpoint",
    )
    return "https://huggingface.co/" + repo_id


def download_training_corpora(cache_dir: str | Path) -> tuple[Path, Path] | None:
    """Download optional private JSONL corpora; return None to use repository corpora."""
    repo_id = _repo_id("FROSS_HF_DATASET_REPO")
    if not repo_id:
        return None
    from huggingface_hub import hf_hub_download

    token = _token() or None
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename in ("fross_corpus.jsonl", "fross_teacher_corpus.jsonl"):
        try:
            source = Path(hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                token=token,
                revision=os.environ.get("FROSS_HF_DATASET_REVISION", "main"),
            ))
            target = root / filename
            shutil.copyfile(source, target)
            paths.append(target)
        except Exception:
            if filename == "fross_corpus.jsonl":
                raise
            paths.append(Path())
    return paths[0], paths[1]


def upload_training_dataset(corpus_path: str | Path) -> str | None:
    """Store the exact merged corpus used for a training run in a private dataset repo."""
    repo_id = _repo_id("FROSS_HF_DATASET_REPO")
    token = _token()
    if not repo_id or not token:
        return None
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(corpus_path),
        path_in_repo="fross_corpus.jsonl",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Store FROSS training corpus snapshot",
    )
    return "https://huggingface.co/datasets/" + repo_id


def download_training_checkpoint(destination: str | Path) -> str | None:
    """Restore the private full training checkpoint so a staged run can resume."""
    repo_id = _repo_id("FROSS_HF_MODEL_REPO")
    if not repo_id:
        return None
    from huggingface_hub import hf_hub_download
    import torch

    cached = Path(hf_hub_download(
        repo_id=repo_id,
        filename=os.environ.get("FROSS_HF_TRAINING_FILENAME", "fross-training-checkpoint.pt"),
        repo_type="model",
        token=_token() or None,
        revision=os.environ.get("FROSS_HF_MODEL_REVISION", "main"),
    ))
    max_bytes = int(os.environ.get("FROSS_HF_MAX_TRAINING_CHECKPOINT_BYTES", str(2 * 1024 * 1024 * 1024)))
    if cached.stat().st_size < MIN_CHECKPOINT_BYTES or cached.stat().st_size > max_bytes:
        raise ValueError("Hugging Face training checkpoint size is outside the configured safety limit.")
    checkpoint = torch.load(cached, map_location="cpu", weights_only=True)
    metrics = checkpoint.get("metrics") if isinstance(checkpoint, dict) else None
    config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    resume_state = checkpoint.get("resume_state") if isinstance(checkpoint, dict) else None
    if (
        not isinstance(metrics, dict)
        or not isinstance(config, dict)
        or not isinstance(resume_state, dict)
        or checkpoint.get("version") != "FROSS Transformer 1.6"
        or int(checkpoint.get("format_version", 0)) != 3
        or int(metrics.get("training_steps", 0)) < 1
        or int(config.get("block_size", 0)) != 4096
        or int(config.get("n_embd", 0)) != 520
        or int(config.get("n_head", 0)) != 8
    ):
        raise ValueError("Hugging Face training checkpoint is not resumable FROSS Brain 1.6 data.")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".huggingface-training-part")
    try:
        shutil.copyfile(cached, partial)
        with partial.open("rb+") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return "huggingface-training:" + repo_id


def upload_training_checkpoint(path: str | Path) -> str | None:
    """Persist the optimizer/RNG checkpoint used to resume staged training."""
    repo_id = _repo_id("FROSS_HF_MODEL_REPO")
    token = _token()
    if not repo_id or not token:
        return None
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=os.environ.get("FROSS_HF_TRAINING_FILENAME", "fross-training-checkpoint.pt"),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Save resumable FROSS Brain 1.6 training checkpoint",
    )
    return "https://huggingface.co/" + repo_id

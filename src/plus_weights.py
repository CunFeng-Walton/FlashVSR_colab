"""Resolve FlashVSR+ checkpoints without importing the optional engine package.

Under ``models_dir/FlashVSR_plus``, Base and Turbo use their upstream
subdirectories and share ``TCDecoder.ckpt``. V1 accepts either the upstream
Plus filenames in ``v1/`` or the original FlashVSR-v1.1 filenames. Existing
files are local overrides; missing files are downloaded at pinned revisions.
An optional ``posi_prompt.pth`` in this directory overrides the bundled prompt.
"""

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download


PLUS_REPO = "ruchangyao/FlashVSR_plus"
PLUS_REVISION = "46b79520946ac67dec94d1566490690953c7debc"
V1_REPO = "JunhaoZhuang/FlashVSR-v1.1"
V1_REVISION = "2aa7e1f3ab50e743537d1eca243fb0bff442b336"


@dataclass(frozen=True)
class PlusWeights:
    dit: Path
    lq_projection: Path
    context: Path
    tiny_decoder: Path


def _resolve_file(root: Path, local_names: tuple[str, ...], repo: str,
                  revision: str, filename: str, download_dir: Path) -> Path:
    for name in local_names:
        candidate = root / name
        if candidate.is_file():
            return candidate
    # local_dir preserves the repository filenames and supports HF offline mode.
    # https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download#huggingface_hub.hf_hub_download
    return Path(hf_hub_download(repo_id=repo, filename=filename,
                                revision=revision, local_dir=download_dir))


def resolve_plus_weights(preset: str, models_dir: str | Path) -> PlusWeights:
    """Return paths for a preset, downloading only missing model components."""
    preset = preset.lower()
    if preset not in ("base", "turbo", "v1"):
        raise ValueError(f"Unknown FlashVSR+ preset: {preset!r}")

    root = Path(models_dir).expanduser() / "FlashVSR_plus"
    if preset == "v1":
        directory = root / "v1"
        dit = _resolve_file(directory, ("dit.safetensors", "diffusion_pytorch_model_streaming_dmd.safetensors"),
                            V1_REPO, V1_REVISION, "diffusion_pytorch_model_streaming_dmd.safetensors", directory)
        projection = _resolve_file(directory, ("lq_proj_in.safetensors", "LQ_proj_in.ckpt"),
                                   V1_REPO, V1_REVISION, "LQ_proj_in.ckpt", directory)
    else:
        dit = _resolve_file(root, (f"{preset}/dit.safetensors",),
                            PLUS_REPO, PLUS_REVISION, f"{preset}/dit.safetensors", root)
        projection = _resolve_file(root, (f"{preset}/lq_proj_in.safetensors",),
                                   PLUS_REPO, PLUS_REVISION, f"{preset}/lq_proj_in.safetensors", root)

    decoder = _resolve_file(root, ("TCDecoder.ckpt",), PLUS_REPO, PLUS_REVISION,
                            "TCDecoder.ckpt", root)
    context = root / "posi_prompt.pth"
    if not context.is_file():
        context = Path(__file__).resolve().parent.parent / "posi_prompt.pth"
    if not context.is_file():
        raise FileNotFoundError(f"FlashVSR+ prompt tensor not found: {context}")
    return PlusWeights(dit=dit, lq_projection=projection, context=context, tiny_decoder=decoder)

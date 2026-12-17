import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.plus_weights import (
    PLUS_REPO,
    PLUS_REVISION,
    V1_REPO,
    V1_REVISION,
    resolve_plus_weights,
)


class PlusWeightsTests(unittest.TestCase):
    def test_local_overrides_do_not_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "FlashVSR_plus"
            for name in ("base/dit.safetensors", "base/lq_proj_in.safetensors",
                         "TCDecoder.ckpt", "posi_prompt.pth"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"local")
            with patch("src.plus_weights.hf_hub_download") as download:
                weights = resolve_plus_weights("BASE", directory)
            download.assert_not_called()
            self.assertEqual(weights.dit, root / "base/dit.safetensors")
            self.assertEqual(weights.lq_projection, root / "base/lq_proj_in.safetensors")
            self.assertEqual(weights.tiny_decoder, root / "TCDecoder.ckpt")
            self.assertEqual(weights.context, root / "posi_prompt.pth")

    def test_preset_downloads_only_its_pinned_components(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "FlashVSR_plus"
            def download(**kwargs):
                return str(Path(kwargs["local_dir"]) / kwargs["filename"])
            with patch("src.plus_weights.hf_hub_download", side_effect=download) as mock:
                weights = resolve_plus_weights("turbo", directory)
            self.assertEqual(mock.call_args_list, [
                unittest.mock.call(repo_id=PLUS_REPO, filename="turbo/dit.safetensors", revision=PLUS_REVISION, local_dir=root),
                unittest.mock.call(repo_id=PLUS_REPO, filename="turbo/lq_proj_in.safetensors", revision=PLUS_REVISION, local_dir=root),
                unittest.mock.call(repo_id=PLUS_REPO, filename="TCDecoder.ckpt", revision=PLUS_REVISION, local_dir=root),
            ])
            self.assertEqual(weights.dit, root / "turbo/dit.safetensors")
            self.assertEqual(weights.context, Path(__file__).resolve().parent / "posi_prompt.pth")

    def test_v1_original_and_plus_names_can_be_mixed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "FlashVSR_plus"
            v1 = root / "v1"
            v1.mkdir(parents=True)
            (v1 / "dit.safetensors").write_bytes(b"override")
            (root / "TCDecoder.ckpt").write_bytes(b"decoder")
            def download(**kwargs):
                return str(Path(kwargs["local_dir"]) / kwargs["filename"])
            with patch("src.plus_weights.hf_hub_download", side_effect=download) as mock:
                weights = resolve_plus_weights("v1", directory)
            mock.assert_called_once_with(repo_id=V1_REPO, filename="LQ_proj_in.ckpt",
                                         revision=V1_REVISION, local_dir=v1)
            self.assertEqual(weights.dit, v1 / "dit.safetensors")
            self.assertEqual(weights.lq_projection, v1 / "LQ_proj_in.ckpt")

    def test_unknown_preset_fails_before_downloading(self):
        with patch("src.plus_weights.hf_hub_download") as download:
            with self.assertRaises(ValueError):
                resolve_plus_weights("unknown", "/unused")
        download.assert_not_called()


if __name__ == "__main__":
    unittest.main()

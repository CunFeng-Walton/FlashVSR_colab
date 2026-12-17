import argparse
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from cli_main import parse_args, _resume_checkpoint_state
from src.media import MediaError
from src.plus_engine import run_plus_chunk
from src.plus_weights import PlusWeights


class PlusChunkTests(unittest.TestCase):
    def test_portrait_padding_preserves_border_colors_and_tail_frames(self):
        for count in (1, 2, 17):
            with self.subTest(count=count):
                # Entirely positive model output exercises fixed [-1, 1] conversion.
                frames = torch.linspace(0.65, 1, count * 10 * 6 * 3).reshape(count, 10, 6, 3)
                def infer(*, lq_video, fps):
                    self.assertEqual(lq_video.shape, (1, 3, count, 128, 128))
                    self.assertEqual(fps, 60)
                    torch.testing.assert_close(lq_video[:, :, :, 0, 0], lq_video[:, :, :, 54, 58])
                    return SimpleNamespace(video=lq_video)
                result = run_plus_chunk(SimpleNamespace(infer=infer), frames, 12, 20, 60)
                expected = torch.nn.functional.interpolate(frames.permute(0, 3, 1, 2), (20, 12),
                    mode='bicubic', align_corners=False).clamp(0, 1).permute(0, 2, 3, 1)
                torch.testing.assert_close(result, expected)

    def test_partial_or_nonfinite_output_cannot_be_published(self):
        for video in (torch.zeros(1, 3, 1, 128, 128), torch.full((1, 3, 2, 128, 128), float('nan'))):
            pipe = SimpleNamespace(infer=lambda **kw: SimpleNamespace(video=video))
            with self.assertRaises(ValueError):
                run_plus_chunk(pipe, torch.zeros(2, 16, 16, 3), 16, 16, 24)


class PlusResumeTests(unittest.TestCase):
    def test_resume_rejects_changed_weight_bytes_or_preset_without_writing_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / name for name in ('dit', 'lq', 'context', 'decoder')]
            for path in files:
                path.write_bytes(path.name.encode())
            weights = PlusWeights(*files)
            args = argparse.Namespace(input=files[0], plus_preset='base', audio=None, frame_chunk_size=17)
            reader = SimpleNamespace(start_frame=0, end_frame=17, fps=24)
            def resume():
                return _resume_checkpoint_state(args, reader, root / 'out.mp4', 24, (256, 256), weights)
            chunks, _ = resume()
            manifest = chunks / 'resume_manifest.json'
            receipt = manifest.read_bytes()
            args.plus_preset = 'turbo'
            with self.assertRaises(MediaError):
                resume()
            args.plus_preset = 'base'
            files[1].write_bytes(b'different projection')
            with self.assertRaises(MediaError):
                resume()
            self.assertEqual(manifest.read_bytes(), receipt)

    def test_continuous_stream_rejects_invalid_cadence_or_independent_chunks(self):
        for extra, expected in (
            ([], 'requires --plus-preset'),
            (['--plus-preset', 'turbo', '--resume'], 'cannot use --resume'),
            (['--plus-preset', 'turbo', '--frame_chunk_size', '17'], 'independent'),
            (['--plus-preset', 'turbo', '--plus-decode-every', '0'], 'positive multiple'),
            (['--plus-preset', 'turbo', '--plus-decode-every', '-4'], 'positive multiple'),
            (['--plus-preset', 'turbo', '--plus-decode-every', '6'], 'positive multiple'),
        ):
            with self.subTest(extra=extra), patch('sys.argv', ['cli', '-i', 'in', '-o', 'out',
                    '--plus-decode-every', '16', *extra]), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    parse_args()
                self.assertIn(expected, err.getvalue())

    def test_legacy_flags_not_silently_ignored_by_plus(self):
        with patch('sys.argv', ['cli', '-i', 'in', '-o', 'out', '--plus-preset', 'turbo', '--mode', 'tiny']), \
             contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            parse_args()
        self.assertIn('--mode belongs to the legacy engine', err.getvalue())

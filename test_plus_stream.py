import importlib.util
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from src.plus_engine import run_plus_stream


class _Reader:
    def __init__(self, frames, *, start=11, advertised_frames=None, chunk_size=3):
        self.frames = frames
        self.start_frame = start
        self.end_frame = start + (len(frames) if advertised_frames is None else advertised_frames)
        self.fps = 24.0
        self.chunk_size = chunk_size
        self.position = 0

    def __iter__(self):
        while self.position < len(self.frames):
            start = self.position
            self.position = min(start + self.chunk_size, len(self.frames))
            yield self.frames[start:self.position]


class _Projection(torch.nn.Module):
    def clear_cache(self):
        pass

    def stream_forward(self, frames):
        return [frames.new_zeros((1, 1))]


class _Denoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.LQ_proj_in = _Projection()

    def forward_stream(self, latents, timestep, context, *, layer_conditions, state):
        return torch.zeros_like(latents)


class _Decoder:
    def __init__(self, effect='identity'):
        self.effect = effect

    def reset(self):
        self.output_count = 0

    def decode_stream_segment(self, latents, lq_video, *, first=False):
        if self.effect == 'blur':
            batch, channels, count, height, width = lq_video.shape
            images = lq_video.permute(0, 2, 1, 3, 4).reshape(-1, channels, height, width)
            images = F.avg_pool2d(images, kernel_size=3, stride=1, padding=1)
            video = images.reshape(batch, count, channels, height, width).permute(0, 2, 1, 3, 4)
        elif self.effect == 'position':
            height, width = lq_video.shape[-2:]
            y = torch.arange(height, device=lq_video.device).view(1, 1, 1, height, 1)
            x = torch.arange(width, device=lq_video.device).view(1, 1, 1, 1, width)
            video = lq_video + (2 * y + x) / 1024
        elif self.effect == 'nonfinite':
            video = torch.full_like(lq_video, float('nan'))
        elif self.effect == 'temporal':
            count = lq_video.shape[2]
            values = torch.arange(self.output_count, self.output_count + count, device=lq_video.device)
            video = torch.zeros_like(lq_video) + values.view(1, 1, -1, 1, 1) / 100
            self.output_count += count
        elif self.effect == 'short':
            video = lq_video[:, :, :-1]
        else:
            video = lq_video
        return SimpleNamespace(video=video)


def _pipeline(*, compression=4, effect='identity', decode_every=4):
    from flashvsr_plus import DecoderConfig, InferenceConfig, ModelBundle, build_inference_pipeline
    from inference.loading.model_bundle import FlowMatchInferenceScheduler

    config = InferenceConfig(
        device='cpu', dtype='fp32', decoder=DecoderConfig(decode_every=decode_every),
        temporal_compression=compression,
    )
    bundle = ModelBundle(_Denoiser(), _Decoder(effect), FlowMatchInferenceScheduler(), torch.zeros(1, 1))
    return build_inference_pipeline(config, bundle=bundle)


@unittest.skipUnless(importlib.util.find_spec('flashvsr_plus'), 'FlashVSR+ is not installed')
class PlusStreamTests(unittest.TestCase):
    def test_multiple_segments_and_tail_keep_every_frame(self):
        for compression, count in ((1, 19), (2, 27), (4, 51)):
            with self.subTest(compression=compression):
                frames = torch.linspace(0.05, 0.95, count * 3 * 5 * 3).reshape(count, 3, 5, 3)
                reader = _Reader(frames)
                outputs, read_at_output = [], []

                def collect(output):
                    self.assertEqual(output.device.type, 'cpu')
                    self.assertEqual(output.dtype, torch.float32)
                    self.assertEqual(output.shape[1:], (3, 5, 3))
                    self.assertTrue(torch.all((output >= 0) & (output <= 1)))
                    outputs.append(output)
                    read_at_output.append(reader.position)

                run_plus_stream(_pipeline(compression=compression), reader, 5, 3, collect)
                self.assertGreater(len(outputs), 1)
                self.assertLess(read_at_output[0], count)
                torch.testing.assert_close(torch.cat(outputs), frames, atol=1e-6, rtol=0)

    def test_longer_decode_intervals_preserve_segments_and_tail(self):
        for interval, compression, count in ((8, 4, 51), (12, 4, 51), (8, 2, 27), (12, 1, 19)):
            with self.subTest(interval=interval, compression=compression):
                frames = torch.linspace(0.1, 0.9, count * 2 * 2 * 3).reshape(count, 2, 2, 3)
                outputs = []
                pipe = _pipeline(compression=compression, decode_every=interval)
                run_plus_stream(pipe, _Reader(frames), 2, 2, outputs.append)
                self.assertGreater(len(outputs), 1)
                torch.testing.assert_close(torch.cat(outputs), frames, atol=1e-6, rtol=0)

    def test_temporal_state_continues_across_segment_boundaries(self):
        frames = torch.full((51, 2, 2, 3), 0.5)
        outputs = []
        run_plus_stream(_pipeline(effect='temporal'), _Reader(frames), 2, 2, outputs.append)
        expected = 0.5 + torch.arange(51, dtype=torch.float32) / 200
        expected = expected.view(51, 1, 1, 1).expand(51, 2, 2, 3)
        torch.testing.assert_close(torch.cat(outputs), expected, atol=1e-6, rtol=0)

    def test_short_and_boundary_lengths_preserve_tail(self):
        for count in (1, 14, 17, 30):
            with self.subTest(count=count):
                frames = torch.linspace(0.2, 0.9, count * 3 * 2 * 3).reshape(count, 3, 2, 3)
                outputs = []
                run_plus_stream(_pipeline(), _Reader(frames), 2, 3, outputs.append)
                torch.testing.assert_close(torch.cat(outputs), frames, atol=1e-6, rtol=0)

    def test_model_receives_replicated_edges(self):
        pixels = torch.tensor([[0.2, 0.4], [0.6, 0.8]])
        frames = pixels.unsqueeze(0).unsqueeze(-1).expand(1, 2, 2, 3).clone()
        outputs = []
        run_plus_stream(_pipeline(effect='blur'), _Reader(frames), 2, 2, outputs.append)
        expected = torch.tensor([[0.4, 7 / 15], [8 / 15, 0.6]])
        expected = expected.unsqueeze(0).unsqueeze(-1).expand(1, 2, 2, 3)
        torch.testing.assert_close(torch.cat(outputs), expected, atol=1e-6, rtol=0)

    def test_resize_uses_centered_padding_and_cropping(self):
        frames = torch.full((1, 1, 1, 3), 0.5)
        outputs = []
        run_plus_stream(_pipeline(effect='position'), _Reader(frames), 5, 3, outputs.append)
        expected_offsets = torch.tensor([
            [185, 186, 187, 188, 189],
            [187, 188, 189, 190, 191],
            [189, 190, 191, 192, 193],
        ])
        expected = (0.5 + expected_offsets / 2048).unsqueeze(0).unsqueeze(-1).expand(1, 3, 5, 3)
        torch.testing.assert_close(torch.cat(outputs), expected, atol=1e-6, rtol=0)

    def test_nonfinite_output_is_not_published(self):
        outputs = []
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            run_plus_stream(_pipeline(effect='nonfinite'), _Reader(torch.ones(1, 2, 2, 3)), 2, 2, outputs.append)
        self.assertEqual(outputs, [])

    def test_short_reader_cannot_publish_a_complete_video(self):
        reader = _Reader(torch.ones(3, 2, 2, 3), advertised_frames=4)
        with self.assertRaisesRegex(ValueError, 'frame'):
            run_plus_stream(_pipeline(), reader, 2, 2, lambda output: None)

    def test_missing_decoded_frames_are_rejected(self):
        reader = _Reader(torch.ones(30, 2, 2, 3))
        with self.assertRaisesRegex(ValueError, 'returned .* frames'):
            run_plus_stream(_pipeline(effect='short'), reader, 2, 2, lambda output: None)

    def test_writer_failure_stops_reading(self):
        reader = _Reader(torch.ones(51, 2, 2, 3))

        def fail(output):
            raise RuntimeError('encoder failed')

        with self.assertRaisesRegex(RuntimeError, 'encoder failed'):
            run_plus_stream(_pipeline(), reader, 2, 2, fail)
        self.assertLess(reader.position, 51)

"""Bridge the installed FlashVSR+ pipeline to the CLI's RGB chunk reader/writer."""

import torch
import torch.nn.functional as F


def require_plus_runtime():
    try:
        import flashvsr_plus
    except ImportError as exc:
        raise ImportError(
            f"Cannot load FlashVSR+ ({exc}). Install requirements-plus.txt in the CLI environment."
        ) from exc
    return flashvsr_plus


def plus_config(preset, device, dtype, attention_mode, seed, color_fix):
    plus = require_plus_runtime()
    old_gpu = torch.cuda.get_device_capability(device) < (8, 0)
    if old_gpu and attention_mode not in ('auto', 'sdpa'):
        raise ValueError(f"{attention_mode} is not supported on this GPU; select sdpa or auto.")
    kernel = 'block_sparse' if attention_mode == 'block_sparse_attention' else attention_mode
    config = plus.stream_config_for_mode(
        preset, device=device, seed=seed, color_correction=color_fix,
        hardware_profile='generic' if old_gpu or kernel == 'sdpa' else 'auto',
        attn_kernel=kernel, tiny_decoder_channels_last=(dtype == torch.bfloat16),
    )
    config.dtype = {torch.float16: 'fp16', torch.bfloat16: 'bf16'}[dtype]
    return config


def build_plus_engine(config, weights):
    plus = require_plus_runtime()
    paths = plus.ModelPaths(**{name: str(path) for name, path in vars(weights).items()})
    return plus.build_inference_pipeline(config, paths)


def _plus_padding(target_w, target_h):
    pad_w, pad_h = -target_w % 128, -target_h % 128
    left, top = pad_w // 2, pad_h // 2
    return left, pad_w - left, top, pad_h - top


def _plus_input(frames, target_w, target_h, padding):
    rgb = frames.permute(0, 3, 1, 2)
    if rgb.shape[-2:] != (target_h, target_w):
        rgb = F.interpolate(rgb, size=(target_h, target_w), mode='bicubic', align_corners=False).clamp_(0, 1)
    if any(padding):
        rgb = F.pad(rgb, padding, mode='replicate')
    return rgb.transpose(0, 1).unsqueeze(0).mul(2).sub_(1)


def _plus_output(video, target_w, target_h, padding):
    left, _, top, _ = padding
    cropped = video[0, :, :, top:top + target_h, left:left + target_w]
    if not torch.isfinite(cropped).all():
        raise ValueError('FlashVSR+ produced non-finite RGB values')
    return (
        cropped.permute(1, 2, 3, 0)
        .to(device='cpu', dtype=torch.float32, copy=True)
        .add_(1).mul_(0.5).clamp_(0, 1)
    )


@torch.inference_mode()
def run_plus_chunk(pipeline, frames, target_w, target_h, fps):
    # The model's spatial grid is 128 pixels. Pad edges, never crop source content.
    padding = _plus_padding(target_w, target_h)
    lq = _plus_input(frames, target_w, target_h, padding)
    video = pipeline.infer(lq_video=lq, fps=fps).video
    if video is None or video.shape != lq.shape:
        shape = None if video is None else tuple(video.shape)
        raise ValueError(f"FlashVSR+ returned {shape}; expected {tuple(lq.shape)}")
    return _plus_output(video, target_w, target_h, padding)


@torch.inference_mode()
def run_plus_stream(pipe, reader, target_w, target_h, on_frames):
    """Run one continuous upstream stream and emit cropped CPU RGB segments."""
    # Mirror the pinned pipeline's lazy input, segment writer and seed setup:
    # https://github.com/OpenImagingLab/FlashVSR_Plus/blob/b515ffc6dba57fdc9ad84c66cadd87d05f27590a/inference/pipeline.py
    from inference.config import TEMPORAL_DOWNSAMPLE
    from inference.preprocessing import TemporalVideoStream
    from inference.randomness import set_inference_seed

    padding = _plus_padding(target_w, target_h)
    padded_w = target_w + padding[0] + padding[1]
    padded_h = target_h + padding[2] + padding[3]
    expected_frames = reader.end_frame - reader.start_frame

    def input_chunks():
        for frames in reader:
            if frames.ndim != 4 or frames.shape[-1] != 3 or not frames.shape[0]:
                raise ValueError('Input chunks must be nonempty [F,H,W,3] tensors')
            yield _plus_input(frames, target_w, target_h, padding)

    class SegmentWriter:
        def __init__(self):
            self.frame_count = 0

        def append(self, video):
            if (
                not isinstance(video, torch.Tensor)
                or video.ndim != 5
                or video.shape[:2] != (1, 3)
                or video.shape[-2:] != (padded_h, padded_w)
            ):
                shape = None if video is None else getattr(video, 'shape', None)
                raise ValueError(f"FlashVSR+ returned invalid segment shape {shape}")
            count = video.shape[2]
            compression = pipe.config.temporal_compression
            segment_frames = pipe.config.decoder.decode_every * compression
            if self.frame_count == 0:
                segment_frames -= compression - 1
            expected_segment = min(segment_frames, expected_frames - self.frame_count)
            if count != expected_segment:
                raise ValueError(
                    f"FlashVSR+ returned {count} segment frames; expected {expected_segment}"
                )
            if count:
                on_frames(_plus_output(video, target_w, target_h, padding))
                self.frame_count += count

    stream = TemporalVideoStream(
        input_chunks(), pipe.config.temporal_compression, TEMPORAL_DOWNSAMPLE
    )
    writer = SegmentWriter()
    try:
        set_inference_seed(pipe.config.seed)
        pipe.runner.run(stream, None, segment_writer=writer, output_frame_limit=expected_frames)
        if stream.source_frames != expected_frames:
            raise ValueError(
                f"Input yielded {stream.source_frames} frames; expected {expected_frames}"
            )
        if writer.frame_count != stream.source_frames:
            raise ValueError(
                f"FlashVSR+ returned {writer.frame_count} frames; expected {stream.source_frames}"
            )
        return writer.frame_count
    finally:
        stream.close()

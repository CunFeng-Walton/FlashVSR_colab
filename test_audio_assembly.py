"""
Focused real-FFmpeg regression tests for audio handling and chunk assembly.
Covers:
1. Video frame preservation with short audio (avoiding -shortest truncation).
2. Failure visibility on audio mux failure (no silent -an fallback).
3. Audio source trimming (--start_frame/--end_frame audio alignment).
4. Inherently silent source video handling.
5. Incomplete/corrupted chunk rejection prior to publishing.
6. MediaTools.validate_video verification.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.media import MediaTools, MediaError
from src.resumable import assemble_chunks


def create_test_video(path: str, duration_sec: float = 2.0, fps: int = 24, width: int = 128, height: int = 128):
    """Creates a real H.264 video file using FFmpeg testsrc."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=duration={duration_sec}:size={width}x{height}:rate={fps}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        path
    ]
    subprocess.run(cmd, check=True)


def create_test_audio(path: str, duration_sec: float = 2.0, sample_rate: int = 44100):
    """Creates a real AAC audio file using FFmpeg sine lavfi filter."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"sine=duration={duration_sec}:frequency=1000:sample_rate={sample_rate}",
        "-c:a", "aac", "-b:a", "128k",
        path
    ]
    subprocess.run(cmd, check=True)


def create_test_video_with_audio(path: str, video_dur: float = 2.0, audio_dur: float = 2.0, fps: int = 24):
    """Creates a real MP4 file containing both a video stream and an audio stream."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=duration={video_dur}:size=128x128:rate={fps}",
        "-f", "lavfi", "-i", f"sine=duration={audio_dur}:frequency=1000:sample_rate=44100",
        "-c:v", "libx264", "-c:a", "aac",
        "-map", "0:v:0", "-map", "1:a:0",
        path
    ]
    subprocess.run(cmd, check=True)


class TestAudioAssemblyRegressions(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="flashvsr_audio_test_")
        self.media = MediaTools()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_short_audio_does_not_truncate_video_frames(self):
        """
        Regression: When audio is shorter than the concatenated chunks,
        assemble_chunks must NOT truncate video frames via -shortest.
        Total video: 2 chunks * 48 frames (2.0s @ 24fps) = 96 frames (4.0s).
        Audio: 1.0s.
        With old -shortest, video was truncated to ~24 frames (1.0s).
        """
        c1 = os.path.join(self.test_dir, "chunk_0.mp4")
        c2 = os.path.join(self.test_dir, "chunk_1.mp4")
        create_test_video(c1, duration_sec=2.0, fps=24)  # 48 frames
        create_test_video(c2, duration_sec=2.0, fps=24)  # 48 frames

        short_audio_source = os.path.join(self.test_dir, "short_audio.mp4")
        create_test_video_with_audio(short_audio_source, video_dur=1.0, audio_dur=1.0, fps=24)

        dest = os.path.join(self.test_dir, "assembled.mp4")
        ok = assemble_chunks(
            chunk_paths=[c1, c2],
            source_video=short_audio_source,
            destination=dest,
            fps=24.0,
            keep_audio=True
        )
        self.assertTrue(ok)
        self.assertTrue(os.path.exists(dest))

        # Output video must have all 96 frames preserved!
        info = self.media.probe(dest)
        vstream = [s for s in info["streams"] if s["codec_type"] == "video"][0]
        # Check nb_frames or packet count
        frames = int(vstream.get("nb_frames") or 0)
        if frames == 0:
            res = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                 "-show_entries", "stream=nb_read_packets", "-of", "default=noprint_wrappers=1:nokey=1", dest],
                capture_output=True, text=True, check=True
            )
            frames = int(res.stdout.strip())
        self.assertEqual(frames, 96, f"Expected 96 video frames, but got {frames} (short audio truncated video!)")

    def test_audio_failure_raises_media_error_never_silent_fallback(self):
        """
        Regression: Explicit or requested audio mux failure must NOT silently
        fall back to -an and publish a silent video. It must raise MediaError.
        """
        c1 = os.path.join(self.test_dir, "chunk_0.mp4")
        create_test_video(c1, duration_sec=1.0, fps=24)

        # Corrupted audio source
        corrupt_audio = os.path.join(self.test_dir, "corrupt_audio.mp4")
        with open(corrupt_audio, "wb") as f:
            f.write(b"NOT_A_VALID_MEDIA_FILE_HEADER")

        dest = os.path.join(self.test_dir, "output.mp4")
        with self.assertRaises(MediaError):
            assemble_chunks(
                chunk_paths=[c1],
                source_video=corrupt_audio,
                destination=dest,
                fps=24.0,
                keep_audio=True
            )
        self.assertFalse(os.path.exists(dest), "Destination should not be published on audio error")

    def test_audio_source_trimming(self):
        """
        assemble_chunks must support audio_start_seconds and audio_duration_seconds
        to trim source audio matching --start_frame and --end_frame.
        """
        c1 = os.path.join(self.test_dir, "chunk_0.mp4")
        create_test_video(c1, duration_sec=3.0, fps=24)  # 72 frames

        audio_source = os.path.join(self.test_dir, "long_source.m4a")
        subprocess.run([
            "ffmpeg", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=880:duration=8",
            "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1[a]",
            "-map", "[a]", "-c:a", "aac", audio_source,
        ], check=True)

        dest = os.path.join(self.test_dir, "trimmed.mp4")
        # Trim audio from 2.0s with duration 3.0s
        ok = assemble_chunks(
            chunk_paths=[c1],
            source_video=audio_source,
            destination=dest,
            fps=24.0,
            keep_audio=True,
            audio_start_seconds=2.0,
            audio_duration_seconds=3.0
        )
        self.assertTrue(ok)
        self.assertTrue(os.path.exists(dest))

        info = self.media.probe(dest)
        astreams = [s for s in info["streams"] if s["codec_type"] == "audio"]
        self.assertEqual(len(astreams), 1)
        audio_dur = float(astreams[0]["duration"])
        self.assertAlmostEqual(audio_dur, 3.0, delta=0.2)
        import numpy as np
        samples = np.frombuffer(subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", dest, "-t", "0.5",
            "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
        ]), dtype=np.float32)
        spectrum = np.abs(np.fft.rfft(samples))
        peak_hz = np.fft.rfftfreq(samples.size, 1 / 16000)[spectrum.argmax()]
        self.assertAlmostEqual(peak_hz, 880.0, delta=5.0)

    def test_inherently_silent_source_video_allowed(self):
        """
        When keep_audio=True but source video has no audio tracks,
        assemble_chunks should succeed producing video-only output.
        """
        c1 = os.path.join(self.test_dir, "chunk_0.mp4")
        create_test_video(c1, duration_sec=1.0, fps=24)

        silent_source = os.path.join(self.test_dir, "silent_source.mp4")
        create_test_video(silent_source, duration_sec=1.0, fps=24)

        dest = os.path.join(self.test_dir, "silent_out.mp4")
        ok = assemble_chunks(
            chunk_paths=[c1],
            source_video=silent_source,
            destination=dest,
            fps=24.0,
            keep_audio=True
        )
        self.assertTrue(ok)
        self.assertTrue(os.path.exists(dest))
        self.assertFalse(self.media.has_audio(dest))

    def test_incomplete_or_corrupted_chunk_raises(self):
        """
        If any chunk is missing or corrupted, assembly must fail
        and not publish destination.
        """
        c1 = os.path.join(self.test_dir, "chunk_0.mp4")
        create_test_video(c1, duration_sec=1.0, fps=24)
        c2_missing = os.path.join(self.test_dir, "chunk_missing.mp4")

        dest = os.path.join(self.test_dir, "corrupt_assemble.mp4")
        with self.assertRaises(MediaError):
            assemble_chunks(
                chunk_paths=[c1, c2_missing],
                source_video=None,
                destination=dest,
                fps=24.0,
                keep_audio=False
            )
        self.assertFalse(os.path.exists(dest))

    def test_validate_video_helper(self):
        """
        MediaTools.validate_video should verify dimensions, fps, and frame counts,
        raising MediaError on mismatch.
        """
        v = os.path.join(self.test_dir, "valid.mp4")
        create_test_video(v, duration_sec=2.0, fps=25, width=160, height=120)

        # Successful validation
        self.assertTrue(self.media.validate_video(v, expected_frames=50, fps=25.0, dimensions=(160, 120)))

        # Frame count mismatch
        with self.assertRaises(MediaError):
            self.media.validate_video(v, expected_frames=40)

        # Dimension mismatch
        with self.assertRaises(MediaError):
            self.media.validate_video(v, dimensions=(1920, 1080))

        # FPS mismatch
        with self.assertRaises(MediaError):
            self.media.validate_video(v, fps=30.0)

        # Nonexistent file
        with self.assertRaises(MediaError):
            self.media.validate_video(os.path.join(self.test_dir, "missing.mp4"))

    def test_long_audio_is_capped_without_truncating_video(self):
        """
        When source audio is longer than total video chunks, assemble_chunks
        should cap audio duration to video duration by default so audio does not
        run past the end of video, while keeping all video frames.
        """
        c1 = os.path.join(self.test_dir, "chunk_0.mp4")
        c2 = os.path.join(self.test_dir, "chunk_1.mp4")
        create_test_video(c1, duration_sec=2.0, fps=24)  # 48 frames
        create_test_video(c2, duration_sec=2.0, fps=24)  # 48 frames

        # Audio is 10.0 seconds
        long_audio = os.path.join(self.test_dir, "long_audio.mp4")
        create_test_video_with_audio(long_audio, video_dur=10.0, audio_dur=10.0, fps=24)

        dest = os.path.join(self.test_dir, "assembled_long.mp4")
        ok = assemble_chunks(
            chunk_paths=[c1, c2],
            source_video=long_audio,
            destination=dest,
            fps=24.0,
            keep_audio=True,
            audio_duration_seconds=None  # Should auto-cap to 4.0s
        )
        self.assertTrue(ok)
        self.assertTrue(os.path.exists(dest))

        # Validate all 96 video frames remain intact
        self.assertTrue(self.media.validate_video(dest, expected_frames=96, fps=24.0))

        # Audio duration should be ~4.0s, not 10.0s
        info = self.media.probe(dest)
        astream = [s for s in info["streams"] if s["codec_type"] == "audio"][0]
        self.assertAlmostEqual(float(astream["duration"]), 4.0, delta=0.2)

    def test_audio_sample_rate_and_pts_preserved(self):
        """
        Check that audio stream timestamps start cleanly at 0 and sample rate is preserved.
        """
        c1 = os.path.join(self.test_dir, "chunk_0.mp4")
        create_test_video(c1, duration_sec=2.0, fps=24)

        audio_path = os.path.join(self.test_dir, "audio_48k.mp4")
        create_test_audio(audio_path, duration_sec=5.0, sample_rate=48000)

        dest = os.path.join(self.test_dir, "assembled_sr.mp4")
        ok = assemble_chunks(
            chunk_paths=[c1],
            source_video=audio_path,
            destination=dest,
            fps=24.0,
            keep_audio=True,
            audio_start_seconds=1.0,
            audio_duration_seconds=2.0
        )
        self.assertTrue(ok)

        info = self.media.probe(dest)
        astream = [s for s in info["streams"] if s["codec_type"] == "audio"][0]
        self.assertEqual(int(astream.get("sample_rate", 0)), 48000)
        start_time = float(astream.get("start_time", 0.0))
        self.assertAlmostEqual(start_time, 0.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()

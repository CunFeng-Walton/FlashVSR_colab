"""
Resumable chunked video processing and lossless assembly for FlashVSR.
Enables resilient long-video upscaling across Colab disconnects and timeouts.
"""

import os
import json
import subprocess
from pathlib import Path
from typing import Optional, List, Union

from .media import MediaTools, MediaError


def get_resume_dir(destination: Union[str, Path]) -> Path:
    """Return the dedicated hidden checkpoint directory for a destination video."""
    dest = Path(destination).resolve()
    return dest.parent / f".{dest.name}_chunks"


def load_resume_manifest(chunks_dir: Path) -> Optional[dict]:
    """Read the resume manifest JSON file if it exists and is valid."""
    manifest_file = chunks_dir / "resume_manifest.json"
    if not manifest_file.is_file():
        return None
    try:
        with open(manifest_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "chunks" in data:
            return data
    except Exception:
        pass
    return None


def save_resume_manifest(chunks_dir: Path, manifest: dict) -> None:
    """Save the resume manifest JSON file atomically."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = chunks_dir / "resume_manifest.json"
    temp_file = chunks_dir / "resume_manifest.json.tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    os.replace(temp_file, manifest_file)


def assemble_chunks(
    chunk_paths: List[str],
    source_video: Optional[str],
    destination: Union[str, Path],
    fps: float,
    keep_audio: bool = True,
    audio_start_seconds: float = 0.0,
    audio_duration_seconds: Optional[float] = None,
    expected_frames: Optional[int] = None,
) -> bool:
    """
    Concatenate chunk MP4 files without re-encoding video.
    Optionally muxes and trims audio from source_video if keep_audio is True.

    Parameters:
        chunk_paths: List of file paths to video chunks.
        source_video: Optional path to audio source video/audio file.
        destination: Path to final assembled video file.
        fps: Target frames per second.
        keep_audio: Whether to preserve audio from source_video if present.
        audio_start_seconds: Offset in seconds from which to start audio (for --start_frame).
        audio_duration_seconds: Duration of audio in seconds to mux (for --start_frame/--end_frame).
    """
    if not chunk_paths:
        return False

    media = MediaTools()
    ffmpeg_bin = media.ffmpeg

    # 1. Verify all chunk files exist and are valid videos before assembly
    for cp in chunk_paths:
        cp_path = Path(cp)
        if not cp_path.is_file() or cp_path.stat().st_size == 0:
            raise MediaError(f"Assembly chunk is missing or empty: {cp}")
        if not media.verify_video(cp_path):
            raise MediaError(f"Assembly chunk is not a valid video file: {cp}")

    # 2. Audio source validation
    has_audio = False
    source_audio_path = None
    if keep_audio and source_video:
        src_p = Path(source_video)
        if not src_p.is_file():
            raise MediaError(f"Audio source file not found: {source_video}")
        try:
            probe_data = media.probe(src_p)
        except Exception as e:
            raise MediaError(f"Failed to probe audio source '{source_video}': {e}") from e

        audio_streams = [s for s in probe_data.get("streams", []) if s.get("codec_type") == "audio"]
        if audio_streams:
            has_audio = True
            source_audio_path = str(src_p.resolve())
        else:
            # Legitimate source video without audio + keep_audio -> yield video only
            has_audio = False

    dest_path = Path(destination).resolve()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dest = dest_path.parent / f".{dest_path.name}.assembling.mp4"
    concat_list = dest_path.parent / f".{dest_path.name}.concat_list.txt"

    try:
        with open(concat_list, "w", encoding="utf-8") as f:
            for cp in chunk_paths:
                abs_cp = str(Path(cp).resolve()).replace("'", "'\\''")
                f.write(f"file '{abs_cp}'\n")

        cmd = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
        ]

        if has_audio and source_audio_path:
            # Audio input trimming and duration bounding
            if audio_start_seconds > 0:
                cmd += ["-ss", str(audio_start_seconds)]

            dur_cap = audio_duration_seconds
            if dur_cap is None:
                # Sum chunk durations to cap audio input so audio does not exceed video
                total_dur = 0.0
                for cp in chunk_paths:
                    try:
                        cp_info = media.probe(cp)
                        dur_val = cp_info.get("format", {}).get("duration")
                        if dur_val is not None:
                            total_dur += float(dur_val)
                    except Exception:
                        pass
                if total_dur > 0:
                    dur_cap = total_dur

            if dur_cap is not None and dur_cap > 0:
                cmd += ["-t", str(dur_cap)]

            cmd += ["-i", source_audio_path]

        cmd += ["-c:v", "copy"]

        if has_audio and source_audio_path:
            cmd += [
                "-c:a", "aac",
                "-b:a", "192k",
                "-map", "0:v:0",
                "-map", "1:a:0",
            ]
        else:
            cmd += ["-an"]

        if dest_path.suffix.lower() in (".mp4", ".mov"):
            cmd += ["-movflags", "+faststart"]

        cmd.append(str(temp_dest))

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            err_msg = res.stderr.strip()
            raise MediaError(f"FFmpeg chunk assembly failed (code {res.returncode}): {err_msg}")

        if not temp_dest.is_file() or temp_dest.stat().st_size == 0:
            raise MediaError(f"FFmpeg chunk assembly produced missing or empty output: {temp_dest}")

        media.validate_video(temp_dest, expected_frames=expected_frames, fps=fps)

        if has_audio and not media.has_audio(temp_dest):
            raise MediaError(f"Assembled file is missing expected audio track: {temp_dest}")

        os.replace(temp_dest, dest_path)
        return True
    finally:
        if concat_list.is_file():
            concat_list.unlink(missing_ok=True)
        if temp_dest.is_file():
            temp_dest.unlink(missing_ok=True)


def cleanup_chunks(chunks_dir: Path) -> None:
    """Safely remove intermediate chunk files and manifest after successful assembly."""
    if not chunks_dir.is_dir():
        return
    for item in chunks_dir.iterdir():
        try:
            if item.is_file():
                item.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        chunks_dir.rmdir()
    except OSError:
        pass

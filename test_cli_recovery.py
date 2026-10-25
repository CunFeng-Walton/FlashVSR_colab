import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cli_main import VideoWriter
from src.media import MediaError


class TestEncoderFailures(unittest.TestCase):
    def test_encoder_failure_is_not_success(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            writer = VideoWriter(str(Path(td) / 'output.invalid'), 24, 16, 16)
            with self.assertRaises(MediaError):
                try:
                    writer.write(torch.zeros(1, 16, 16, 3))
                finally:
                    writer.release()

    def test_verbose_encoder_does_not_block(self):
        import shutil
        with tempfile.TemporaryDirectory() as td:
            wrapper = Path(td) / 'verbose_ffmpeg'
            wrapper.write_text(
                '#!' + sys.executable + '\n'
                'import os, sys\n'
                'if "rawvideo" in sys.argv:\n'
                '    sys.stderr.buffer.write(b"encoder diagnostics\\n" * 10000)\n'
                '    sys.stderr.buffer.flush()\n'
                'os.execv(' + repr(shutil.which('ffmpeg')) + ', ["ffmpeg", *sys.argv[1:]])\n'
            )
            wrapper.chmod(0o755)
            output = Path(td) / 'output.mp4'
            script = '''
import torch
import src.media as media
media.find_ffmpeg = lambda: WRAPPER
from cli_main import VideoWriter
writer = VideoWriter(OUTPUT, 24, 16, 16)
writer.write(torch.zeros(2, 16, 16, 3))
writer.release()
'''.replace('WRAPPER', repr(str(wrapper))).replace('OUTPUT', repr(str(output)))
            try:
                result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=15)
            except subprocess.TimeoutExpired:
                self.fail('VideoWriter blocked when encoder stderr exceeded pipe capacity')
            self.assertEqual(result.returncode, 0, result.stderr)
            info = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0', str(output)], text=True)
            self.assertEqual(info.strip(), '2')


class TestCliRecovery(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / 'input.mp4'
        self.output = Path(self.temp.name) / 'output.mp4'
        subprocess.run([
            'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
            'nullsrc=size=32x32:rate=24,geq=lum=20+N*16:cb=128:cr=128', '-frames:v', '12',
            '-c:v', 'libx264', str(self.source),
        ], check=True)

    def run_cli(self, chunk_size=4, fail_on=0):
        script = '''
import sys, torch
import src.processor as processor
processor.init_pipeline = lambda **kwargs: object()
calls = 0
def inference(**kwargs):
    global calls
    calls += 1
    if calls == FAIL_ON:
        raise RuntimeError("injected inference interruption")
    return kwargs["frames"].repeat_interleave(2, 1).repeat_interleave(2, 2)
processor.flashvsr = inference
from cli_main import main
main()
'''.replace('FAIL_ON', str(fail_on))
        return subprocess.run([
            sys.executable, '-c', script, '--input', str(self.source),
            '--output', str(self.output), '--resume', '--frame_chunk_size',
            str(chunk_size), '--device', 'cpu',
        ], capture_output=True, text=True, timeout=45)

    def test_interrupted_run_reports_failure_then_resumes_all_frames(self):
        failed = self.run_cli(fail_on=2)
        self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
        self.assertFalse(self.output.exists())
        resumed = self.run_cli()
        self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
        frames = subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0',
            str(self.output),
        ], text=True)
        self.assertEqual(frames.strip(), '12')
        import numpy as np
        source_pixels = np.frombuffer(subprocess.check_output([
            'ffmpeg', '-v', 'error', '-i', str(self.source),
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
        ]), dtype=np.uint8).reshape(12, 32, 32, 3)
        output_pixels = np.frombuffer(subprocess.check_output([
            'ffmpeg', '-v', 'error', '-i', str(self.output),
            '-vf', 'scale=32:32', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
        ]), dtype=np.uint8).reshape(12, 32, 32, 3)
        errors = np.abs(source_pixels.astype(float) - output_pixels.astype(float)).mean(axis=(1, 2, 3))
        self.assertLess(float(errors.max()), 10.0, 'Resume duplicated or skipped source frames')

    def test_resume_rejects_changed_chunk_boundaries(self):
        self.run_cli(fail_on=2)
        changed = self.run_cli(chunk_size=6)
        self.assertNotEqual(changed.returncode, 0, changed.stdout + changed.stderr)
        self.assertFalse(self.output.exists())

    def test_resume_recomputes_a_damaged_checkpoint(self):
        self.run_cli(fail_on=2)
        chunk_dir = self.output.parent / f'.{self.output.name}_chunks'
        chunk = next(chunk_dir.glob('chunk_*.mp4'))
        chunk.write_bytes(b'interrupted or damaged checkpoint')
        resumed = self.run_cli()
        self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
        frames = subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0',
            str(self.output),
        ], text=True)
        self.assertEqual(frames.strip(), '12')

    def test_resume_survives_moving_source_and_checkpoints(self):
        import shutil
        self.run_cli(fail_on=2)
        moved = Path(self.temp.name) / 'remounted'
        moved.mkdir()
        chunk_dir = self.output.parent / f'.{self.output.name}_chunks'
        shutil.move(str(chunk_dir), str(moved / chunk_dir.name))
        self.source = Path(shutil.move(str(self.source), str(moved / self.source.name)))
        self.output = moved / self.output.name
        resumed = self.run_cli()
        self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
        frames = subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0',
            str(self.output),
        ], text=True)
        self.assertEqual(frames.strip(), '12')


class TestReaderGeometry(unittest.TestCase):
    def test_ffmpeg_fallback_respects_display_rotation(self):
        import numpy as np
        from unittest.mock import patch
        from cli_main import VideoReader
        with tempfile.TemporaryDirectory() as td:
            coded = Path(td) / 'coded.mp4'
            rotated = Path(td) / 'rotated.mp4'
            subprocess.run([
                'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                'testsrc2=size=32x48:rate=24', '-frames:v', '2',
                '-c:v', 'libx264', str(coded),
            ], check=True)
            subprocess.run([
                'ffmpeg', '-v', 'error', '-display_rotation', '90',
                '-i', str(coded), '-c', 'copy', str(rotated),
            ], check=True)
            with patch('cli_main.TORCHCODEC_AVAILABLE', False):
                reader = VideoReader(str(rotated), end_frame=1, chunk_size=1)
                try:
                    frame = next(iter(reader))
                finally:
                    reader.release()
            self.assertEqual(tuple(frame.shape), (1, 32, 48, 3))
            reference = np.frombuffer(subprocess.check_output([
                'ffmpeg', '-v', 'error', '-i', str(rotated), '-frames:v', '1',
                '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
            ]), dtype=np.uint8).reshape(1, 32, 48, 3)
            np.testing.assert_allclose(frame.numpy(), reference / 255.0, atol=1e-6)


if __name__ == '__main__':
    unittest.main()

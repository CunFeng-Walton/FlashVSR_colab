import unittest
import torch
from src.te_speed.spatial import SpatialExecutor, compute_feather_mask, compute_grid
from src.processor import resolve_target_resolution, compute_scaled_and_target_dims


class TestSpatialResolutionRegression(unittest.TestCase):
    def test_spatial_executor_target_dims_partition(self):
        """Regression test: SpatialExecutor with target_dims partitions tiles and maps to canvas."""
        executor = SpatialExecutor(strategy="adaptive_tiles", max_tile_edge=256, blend_overlap=24)
        N, H, W, C = 2, 406, 720, 3
        frames = torch.ones((N, H, W, C), dtype=torch.float32)
        target_w, target_h = 1914, 1080
        target_dims = (target_w, target_h)

        received_tiles = []

        def mock_process_fn(tile_in: torch.Tensor, tile_target_dims=None):
            self.assertIsNotNone(tile_target_dims)
            tw, th = tile_target_dims
            received_tiles.append((tile_in.shape[1], tile_in.shape[2], th, tw))
            # Return uniform ones with the exact tile target dimensions
            return torch.ones((tile_in.shape[0], th, tw, tile_in.shape[3]), dtype=torch.float32)

        output = executor.execute(frames, scale=2, process_fn=mock_process_fn, target_dims=target_dims)

        # 1. Output canvas shape must match target dimensions exactly
        self.assertEqual(output.shape, (N, target_h, target_w, C))

        # 2. Reconstructed output should be close to 1.0 everywhere with smooth cosine blending
        self.assertTrue(torch.allclose(output, torch.ones_like(output), atol=1e-3))

        # 3. Tiles must have been partitioned to tile-sized target_dims, NOT the full (1914, 1080)
        self.assertGreater(len(received_tiles), 1)
        for in_h, in_w, out_h, out_w in received_tiles:
            self.assertLessEqual(in_w, 256)
            self.assertLessEqual(in_h, 256)
            self.assertLess(out_w, 1914)  # No tile should attempt to process 1914 width
            self.assertLess(out_h, 1080)  # No tile should attempt to process 1080 height

    def test_directional_feather_mask_edge_preservation(self):
        """Regression test: Outer edges are not zeroed/darkened when is_* boundary flags are set."""
        # Tile at top-left corner of image (is_top=True, is_left=True, is_bottom=False, is_right=False)
        mask_corner = compute_feather_mask(
            tile_h=64, tile_w=64, overlap=16,
            is_top=True, is_bottom=False, is_left=True, is_right=False
        )
        # Top-left corner (0, 0) should be 1.0 (not 0.0) because it's an outer image boundary
        self.assertAlmostEqual(mask_corner[0, 0, 0, 0].item(), 1.0, places=3)
        # Bottom-right corner (63, 63) should be 0.0 (or close) because it is an internal overlap
        self.assertLess(mask_corner[0, 63, 63, 0].item(), 0.1)

    def test_strict_shape_mismatch_raises_value_error(self):
        """Regression test: Mismatched tile output dimensions raise ValueError without silent cropping."""
        executor = SpatialExecutor(strategy="adaptive_tiles", max_tile_edge=256, blend_overlap=24)
        frames = torch.ones((1, 406, 720, 3), dtype=torch.float32)

        def bad_shape_process_fn(tile_in: torch.Tensor, tile_target_dims=None):
            # Deliberately return wrong dimensions (e.g. static 128x128 regardless of requested tile target)
            return torch.ones((tile_in.shape[0], 128, 128, tile_in.shape[3]), dtype=torch.float32)

        with self.assertRaises(ValueError) as ctx:
            executor.execute(frames, scale=2, process_fn=bad_shape_process_fn, target_dims=(1914, 1080))
        self.assertIn("Tile output shape mismatch", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

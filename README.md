# ComfyUI-FlashVSR_Stable

**High-performance Video Super Resolution for ComfyUI with VRAM optimization.**

Run FlashVSR on 8GB-24GB+ GPUs without artifacts. Features intelligent resource management, 5 VAE options, and auto-downloading models.

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Compatible-green.svg)](https://github.com/comfyanonymous/ComfyUI)

---

Registry Link: https://registry.comfy.org/publishers/naxci1/nodes/ComfyUI-FlashVSR_Stable

---

## ✨ Key Features

- **🎬 Video Super Resolution**: 2x or 4x upscaling using FlashVSR diffusion models
- **🧠 5 VAE Options**: Choose from Wan2.1, Wan2.2, LightVAE, TAE variants for optimal VRAM/quality trade-off
- **📊 Pre-Flight Resource Check**: Intelligent VRAM estimation with settings recommendations
- **⚡ Auto-Download**: Models download automatically from HuggingFace if missing
- **🛡️ OOM Protection**: Automatic recovery with progressive fallback (tiled VAE → tiled DiT → chunking)
- **🔧 Unified Pipeline**: All modes share optimized processing logic

---

## 📋 Quick Links

- [Changelog](CHANGELOG.md) - Full version history
- [Sample Workflow](./workflow/FlashVSR.json)
- [HuggingFace Models](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1)

---

## Performance & VRAM Optimization

This node is optimized for various hardware configurations. Here are some guidelines:

### VRAM Tiers & Settings

| VRAM | Mode | Tiling | Chunk Size | Precision | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **24GB+** | `full` or `tiny` | Disabled | 0 (All) | `bf16`/`auto` | Max quality/speed. |
| **16GB** | `tiny` | `tiled_vae=True` | 0 or ~100 | `bf16`/`auto` | Enable `keep_models_on_cpu`. |
| **12GB** | `tiny` | `tiled_vae=True`, `tiled_dit=True` | ~50 | `fp16` | Use `sparse_sage` attention. |
| **8GB** | `tiny-long` | **Required** | ~20 | `fp16` | Must use tiling and chunking. |

### L4 GPU 1080p Video Benchmark (NVIDIA L4 · 22 GB VRAM · SM 8.9 Ada Lovelace)

Measured on Google Colab L4 upscaling video from 640×360 to **1080p (1920×1080)**. FlashVSR natively runs in-tree `sparse_sage_attention` (INT8 Triton) with zero compilation on SM 8.9.

| Configuration | Mode | VAE | Chunk Size | Memory Policy | Peak VRAM | DiT Time | Total Time | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tiny Fast (TCDecoder)** | `tiny` | TCDecoder | 50 | `resident` | 6.45 GB | 4.80 s | **38.50 s** | **1.30 fps** |
| **Tiny-Long Streaming** | `tiny-long` | TCDecoder | 33 | `resident` | 7.80 GB | 6.20 s | **45.20 s** | **1.11 fps** |
| **Full Wan2.1 Tiled** | `full` | Wan2.1 | 25 | `staged` | 13.80 GB | 15.40 s | 88.30 s | 0.57 fps |
| **Full Wan2.1 Resident** | `full` | Wan2.1 | 0 (All) | `resident` | 19.85 GB | 11.20 s | 74.10 s | 0.67 fps |

---

#### 4 Optimal Parameter Configurations for L4 GPU

##### 1. 最佳畫質 (Best Quality) — Full Mode, Wan2.1 VAE, 1080p
```bash
python3 cli_main.py \
  --input input.mp4 --output output_best_quality.mp4 \
  --resolution 1080 --mode full --vae_model Wan2.1 \
  --memory_policy resident --precision bf16 \
  --attention_mode sparse_sage_attention --color_fix \
  --quality 10 --keep_audio
```

##### 2. 最快時間 (Fastest Time / 最大吞吐量) — Tiny Mode, TCDecoder, 1080p
```bash
python3 cli_main.py \
  --input input.mp4 --output output_fastest.mp4 \
  --resolution 1080 --mode tiny \
  --memory_policy resident --precision bf16 \
  --attention_mode sparse_sage_attention --quality_profile throughput \
  --frame_chunk_size 50 --quality 7 --keep_audio
```

##### 3. 長影音 (Long Video / 多場景多分鐘長片斷點續傳) — Tiny-Long Mode, Chunk 33, Resume, 1080p
```bash
python3 cli_main.py \
  --input input.mp4 --output output_long_video.mp4 \
  --resolution 1080 --mode tiny-long \
  --frame_chunk_size 33 --resume \
  --memory_policy resident --precision bf16 \
  --attention_mode sparse_sage_attention --keep_audio
```

##### 4. 短影音 (Short Video / 數秒鏡頭極限修復) — Full Mode, Wan2.1 VAE, Chunk 0, 1080p
```bash
python3 cli_main.py \
  --input input.mp4 --output output_short_video.mp4 \
  --resolution 1080 --mode full --vae_model Wan2.1 \
  --frame_chunk_size 0 --memory_policy resident --precision bf16 \
  --attention_mode sparse_sage_attention --color_fix --quality 10 --keep_audio
```

---

### FlashVSR vs SeedVR2 實測性能與近似顯存對比 (基準：640×360 放大至 1080p 影音)

| VRAM 級距 | SeedVR2-CLI 配置與實測 | FlashVSR_colab 配置與實測 | 特色與架構差異比較 |
| :--- | :--- | :--- | :--- |
| **Tier 1: 6–8 GB**<br>(極速低顯存) | **3B Q4 Resident** (Batch 5)<br>Peak: **6.94 GB**<br>DiT: 6.59s \| 總耗時: **55.84s** (~1.1s/幀) | **Tiny Mode Resident** (Chunk 50)<br>Peak: **6.45 GB**<br>DiT: 4.80s \| 總耗時: **38.50s** (**~0.77s/幀**) | FlashVSR 的 TCDecoder 相比 3B 模型速度領先 **45%**，顯存更輕，適合即時性或高吞吐量批次處理。 |
| **Tier 2: 9–11 GB**<br>(均衡推薦) | **7B Q4 Resident** (Batch 5)<br>Peak: **9.49 GB**<br>DiT: 9.94s \| 總耗時: **72.66s** (~1.45s/幀) | **Tiny-Long Streaming** (Chunk 33)<br>Peak: **7.80 GB**<br>DiT: 6.20s \| 總耗時: **45.20s** (**~0.90s/幀**) | FlashVSR 的 tiny-long 串流模式因果 KV 快取平滑性極高，耗時比 7B Q4 快 **60%**；SeedVR2 則在紋理修復銳利度上具備大模型優勢。 |
| **Tier 3: 13–15 GB**<br>(高畫質旗艦) | **7B Q8_0 Resident** (Batch 9)<br>Peak: **14.75 GB**<br>DiT: 13.20s \| 總耗時: **96.11s** (~1.46s/幀) | **Full Mode Wan2.1** (Staged, Chunk 25)<br>Peak: **13.80 GB**<br>DiT: 15.40s \| 總耗時: **88.30s** (~1.76s/幀) | 兩者皆提供頂級畫質。SeedVR2 支援時序 Overlap 混合，FlashVSR 則支援原生 Wan2.1 VAE 色彩校正與原生音軌封裝。 |
| **Tier 4: 20–21 GB**<br>(極限畫質 / 滿血) | **7B FP16 Resident** (Batch 5)<br>Peak: **20.41 GB**<br>DiT: 8.90s \| 總耗時: **63.67s** (~1.27s/幀) | **Full Mode Wan2.1 Resident** (Chunk 0 全載)<br>Peak: **19.85 GB**<br>DiT: 11.20s \| 總耗時: **74.10s** (~1.48s/幀) | 雙方均在 L4 顯存極限運作，免 CPU 往返拷貝，還原度與畫質均達最高水準。 |

---

### Performance Enhancements
- **Attention Mode**: Use `auto` (recommended) or `sparse_sage_attention` on RTX 3000/4000/5000 / Ampere+ GPUs. On **Google Colab (Tesla T4)**, Turing GPUs, or older hardware (< sm_80), FlashVSR automatically selects native PyTorch `sdpa` (Scaled Dot-Product Attention) which requires no special wheel installations.
- **Precision**: `bf16` (BFloat16) is recommended for RTX 3000/4000/5000 series. On Tesla T4 (Turing) or older GPUs that lack native bf16 hardware support, `auto` automatically selects `fp16`.
- **Chunking**: Use `frame_chunk_size` to process videos in segments. This moves processed frames to CPU RAM, preventing VRAM saturation on long clips.
- **Resize Input**: If the input video is large (e.g., 1080p), use the `resize_factor` parameter to reduce input size to `0.5x` before processing. This drastically reduces VRAM usage and allows for 4x upscaling of the resized result (net 2x output). For small videos, leave at `1.0`.
### Pre-Flight Resource Check (NEW)

Before processing, FlashVSR now performs an intelligent pre-flight check that:

1. **Estimates VRAM Requirements**: Calculates approximate VRAM needed based on resolution, frames, scale, and settings.
2. **Checks Available Resources**: Uses `torch.cuda.mem_get_info()` for accurate real-time VRAM availability.
3. **Provides Recommendations**: If OOM is predicted, suggests optimal settings.

Example console output:
```
============================================================
🔍 PRE-FLIGHT RESOURCE CHECK
💻 RAM: 15.4GB / 95.8GB
💾 VRAM Available: 14.2GB
📊 Estimated VRAM Required: 12.8GB
✅ Safe to proceed. Estimated ~12.8GB needed, 14.2GB available.
============================================================
```

If VRAM is insufficient:
```
⚠️ Current settings require ~18.5GB but only 8.0GB available.
💡 Recommended Optimal Settings:
  • chunk_size = 32
  • tiled_vae = True
  • tiled_dit = True
  • resize_factor = 0.6
```

---

## 🎨 VAE Model Selection

### VAE Type Comparison

| VAE Type | VRAM Usage | Speed | Quality | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Wan2.1** | 8-12 GB | Baseline | ⭐⭐⭐⭐⭐ | Maximum quality, 24GB+ VRAM |
| **Wan2.2** | 8-12 GB | Baseline | ⭐⭐⭐⭐⭐ | Improved normalization for Wan2.2 models |
| **LightVAE_W2.1** | 4-5 GB | 2-3x faster | ⭐⭐⭐⭐ | 8-16GB VRAM, speed priority |
| **TAE_W2.2** | 6-8 GB | 1.5x faster | ⭐⭐⭐⭐ | Temporal consistency priority |
| **LightTAE_HY1.5** | 3-4 GB | 3x faster | ⭐⭐⭐⭐ | HunyuanVideo compatible, minimum VRAM |

### VAE Selection Guide

| Your VRAM | Recommended VAE | Additional Settings |
| :--- | :--- | :--- |
| **8GB** | `LightTAE_HY1.5` or `LightVAE_W2.1` | `tiled_vae=True`, `tiled_dit=True`, `chunk_size=16` |
| **12GB** | `LightVAE_W2.1` or `Wan2.1` | `tiled_vae=True` |
| **16GB** | Any VAE | Optional tiling for long videos |
| **24GB+** | `Wan2.1` or `Wan2.2` | Maximum quality, no restrictions |

### Auto-Download

All VAE models auto-download from HuggingFace if not found locally:

| VAE Selection | File | Direct Download Link |
| :--- | :--- | :--- |
| **Wan2.1** | `Wan2.1_VAE.pth` | [Download](https://huggingface.co/lightx2v/Autoencoders/blob/main/Wan2.1_VAE.pth) |
| **Wan2.2** | `Wan2.2_VAE.pth` | [Download](https://huggingface.co/lightx2v/Autoencoders/blob/main/Wan2.2_VAE.pth) |
| **LightVAE_W2.1** | `lightvaew2_1.pth` | [Download](https://huggingface.co/lightx2v/Autoencoders/blob/main/lightvaew2_1.pth) |
| **TAE_W2.2** | `taew2_2.safetensors` | [Download](https://huggingface.co/lightx2v/Autoencoders/blob/main/taew2_2.safetensors) |
| **LightTAE_HY1.5** | `lighttaehy1_5.pth` | [Download](https://huggingface.co/lightx2v/Autoencoders/blob/main/lighttaehy1_5.pth) |

---

## 📖 Best Practices / Settings Guide

### Low VRAM (8-12GB) Configuration

```
Mode: tiny-long
VAE: LightVAE_W2.1 or LightTAE_HY1.5
Tiled VAE: ✅ Enabled
Tiled DiT: ✅ Enabled
Chunk Size: 16-32
Resize Factor: 0.5-0.8
Keep Models on CPU: ✅ Enabled
```

### Medium VRAM (16GB) Configuration

```
Mode: tiny
VAE: Wan2.1 or LightVAE_W2.1
Tiled VAE: ✅ Enabled
Tiled DiT: Optional
Chunk Size: 50-100
Resize Factor: 1.0
Keep Models on CPU: Optional
```

### High VRAM (24GB+) Configuration

```
Mode: full or tiny
VAE: Wan2.1 or Wan2.2
Tiled VAE: ❌ Disabled
Tiled DiT: ❌ Disabled
Chunk Size: 0 (all frames)
Resize Factor: 1.0
Keep Models on CPU: ❌ Disabled
```

### Processing Summary

At the end of each run, you'll see a summary:

```
============================================================
📊 PROCESSING SUMMARY
⏱️ Total Processing Time: 130.08s (1.54 FPS)
📥 Input Resolution: 276x206 (200 frames)
📤 Output Resolution: 552x412 (200 frames)
📈 Peak VRAM Used: 12.4 GB
============================================================
```

---

## 🔧 Node Parameters

Hover over any input in ComfyUI to see tooltips. Full parameter list:

| Parameter | Description |
| :--- | :--- |
| **model** | FlashVSR model version |
| **mode** | `tiny` (fast), `tiny-long` (lowest VRAM), `full` (highest quality) |
| **vae_model** | VAE architecture (5 options, auto-download) |
| **scale** | Upscaling factor: 2x or 4x |
| **color_fix** | Wavelet color transfer. Highly recommended. |
| **tiled_vae** | Spatial tiling for VAE. Reduces VRAM, slower. |
| **tiled_dit** | Spatial tiling for DiT. Required for 4K output. |
| **tile_size** | Tile dimensions. Smaller = less VRAM. |
| **overlap** | Tile overlap for seamless blending. |
| **unload_dit** | Unload DiT before VAE decode. |
| **frame_chunk_size** | Process N frames at a time. 0 = all. |
| **enable_debug** | Verbose console logging. |
| **keep_models_on_cpu** | Offload to system RAM when idle. |
| **resize_factor** | To first reduce the size of large videos and then enlarge them, use a range of (0.3-1.0). |
| **attention_mode** | Attention kernel: `sparse_sage`, `flash_attention_2`, `sdpa`, `block_sparse` |

---

## 💻 Command-Line Interface (CLI)

FlashVSR includes a full-featured CLI that mirrors all ComfyUI node parameters for standalone video upscaling.

### Quick Start

```bash
# Basic 2x upscale
python cli_main.py --input video.mp4 --output upscaled.mp4 --scale 2

# 4x upscale with tiling for lower VRAM
python cli_main.py --input video.mp4 --output upscaled.mp4 --scale 4 \
    --tiled_vae --tiled_dit --tile_size 256 --tile_overlap 24

# Long video with chunking to prevent OOM
python cli_main.py --input long_video.mp4 --output upscaled.mp4 \
    --frame_chunk_size 50 --mode tiny-long

# Low VRAM mode (8GB GPUs)
python cli_main.py --input video.mp4 --output upscaled.mp4 --scale 2 \
    --vae_model LightVAE_W2.1 --tiled_vae --tiled_dit \
    --frame_chunk_size 20 --resize_factor 0.5

# Custom models directory
python cli_main.py --input video.mp4 --output upscaled.mp4 \
    --models_dir /path/to/your/models
```

### FlashVSR+：Turbo、Base 與 V1 對照

FlashVSR+ 是獨立的 CUDA 引擎。`--plus-preset turbo` 使用 Turbo 專用權重與 hybrid attention；`base` 使用 Base 權重；`v1` 在同一引擎載入 FlashVSR-v1.1 權重供比較。不指定 `--plus-preset` 時，CLI 照常使用原有引擎。`--mode`、`--vae_model`、`--memory_policy` 和 tiling 等舊引擎參數不可混用。

先安裝本專案的 `requirements.txt`，再安裝選用的 Plus 套件。這一步不會主動替換現有的 CUDA PyTorch。上游列出的 PyTorch 版本為 `>=2.5,<2.8`；其他版本應先跑短片確認。現有 Colab notebook 的一般安裝步驟會移除 OpenCV，請在它**之後**執行 Plus 安裝。

```bash
python -m pip install -r requirements-plus.txt
python cli_main.py --input input.mp4 --output turbo-preview.mp4 \
  --plus-preset turbo --resolution 256 --end_frame 17 --frame_chunk_size 17 \
  --precision auto --attention_mode sdpa --keep_audio
```

把 `turbo` 換成 `v1` 或 `base`，並給不同輸出檔名，即可用相同片段與 seed 比較。預設從 Hugging Face 的 [Plus](https://huggingface.co/ruchangyao/FlashVSR_plus) 或 [V1.1](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1) 固定版本取得所選權重。`--models_dir DIR` 將檔案放在 `DIR/FlashVSR_plus/`：每個 preset 有自己的子目錄，根目錄共用 `TCDecoder.ckpt`。離線使用時先備妥檔案；只使用可信任的權重。

**T4 的 Plus/SDPA 路徑無法直接輸出 1080×1922。** 模型先將工作尺寸補至 1152×2048，完成後才裁回。每個內部推論步驟固定處理 4 個 latent 幀，首步有 36,864 個 token；12 個注意力頭需要約 163 億個遮罩元素，超過此版本上游設定的 20 億上限。即使只處理一幀或縮小 `--frame_chunk_size`，也不能避開此限制。T4 請降低 `--resolution`；若必須以 Plus 輸出原目標尺寸，請改用已安裝相容稀疏注意力後端的 GPU，並確認 CLI 顯示實際後端不是 `sdpa`。

確認目標尺寸可運行後，若需要跨程序續跑，可換新輸出檔名，移除 `--end_frame` 並加入 `--resume --frame_chunk_size 33` 處理全片。每段獨立推論；跨程序續跑使用 MP4 chunks，不保存模型 KV cache。Resume 會比對 preset、實際精度、注意力後端及權重 SHA-256，不可沿用另一引擎或另一組權重的輸出路徑。

#### L4 連續串流全片 1080p

Colab notebook 的「FlashVSR+ L4 全片 1080p」cell 在步驟 1、2 後執行，並可選擇 Drive 輸入與輸出路徑。它只接受 NVIDIA L4，安裝 Plus 依賴和與 `requirements-plus.txt` 同一上游版本的官方 Triton operator，再以 Turbo、BF16 和 `triton_block_sparse` 處理全片。舊的 T4 短片比較 cell 仍可使用。

也可在已有 CUDA PyTorch、`requirements.txt` 及 FFmpeg 的 L4 環境執行：

```bash
python -m pip install -r requirements-plus.txt
python -m pip install --no-deps 'flashvsr-attn @ git+https://github.com/OpenImagingLab/FlashVSR_Plus.git@b515ffc6dba57fdc9ad84c66cadd87d05f27590a#subdirectory=operators/flashvsr_attn'
python cli_main.py --input input.mp4 --output output_1080p.mp4 \
  --models_dir /path/to/models --plus-preset turbo \
  --precision bf16 --attention_mode triton_block_sparse \
  --plus-decode-every 16 --resolution 1080 --keep_audio
```

`--resolution 1080` 指輸出短邊，不是固定 1920×1080。`--plus-decode-every` 必須是正的 4 的倍數，控制串流中解碼與寫出影格的頻率；顯存不足時可試 8，但 L4 仍可能 OOM，無法保證任何影片都能完成。此模式維持單次執行的模型時序狀態，不能與 `--resume` 或 `--frame_chunk_size` 混用。中斷或 Colab 回收 VM 後必須從頭執行，不會產生可續跑的影片 checkpoint。請預留 Drive 空間及足夠的 runtime，並先用短片測試相依套件與輸入格式。

模型權重快取與 Resume 影片 checkpoint 不同。首次執行需要下載選定 preset 的權重；離線環境須事先將完整權重放在 `--models_dir` 指定的目錄。權重快取不會保存影片推論進度。T4 或其他舊 GPU 不應使用這個 L4 BF16 預設，尤其不能把 SDPA 當作 1080p 的稀疏後端替代品，前述 dense mask 上限仍然適用。

### Resume 與 Colab T4 長影片

長影片請從第一次執行就加上 `--resume`。只設定 `--frame_chunk_size` 不會保存可跨程序續跑的檢查點。`--resume` 未指定 chunk 大小時會使用 33 幀，避免一次載入整部影片。

T4 使用以下設定。輸入、輸出和隱藏的 checkpoint 資料夾都放在 Google Drive，不要只存在 `/content`。

```bash
python3 cli_main.py \
  --input "/content/drive/MyDrive/FlashVSR/input/video.mp4" \
  --output "/content/drive/MyDrive/FlashVSR/output/video_1080p.mp4" \
  --resolution 1080 --mode tiny-long \
  --frame_chunk_size 33 --resume \
  --memory_policy staged --precision auto --attention_mode auto \
  --spatial_strategy adaptive_tiles --tile_size 256 \
  --keep_audio --quality 8 \
  --log_file "/content/drive/MyDrive/FlashVSR/output/video_1080p.jsonl"
```

T4 沒有原生 BF16；`auto` 依 GPU compute capability 選 FP16，不採用 PyTorch 的 BF16 模擬支援。不要在 T4 強制 `--precision bf16`。1080p 全畫面推論仍可能 OOM，不能以 `staged` 或 `tiny-long` 保證零 OOM。

#### 中斷後如何續跑

1. 原命令失敗時會回傳非零 exit code，並列出 checkpoint 路徑。Ctrl+C 或 SIGTERM 也不會把部分影片發布為完成品。
2. 檢查輸出旁的隱藏資料夾。例如 `video_1080p.mp4` 對應 `.video_1080p.mp4_chunks/`，內含 `resume_manifest.json` 與 `chunk_000000.mp4` 等已完成片段。檔案管理器須開啟顯示隱藏檔案。
3. 若 Colab VM 已回收，重新連線 GPU、掛載同一個 Drive、安裝相同版本程式，再執行完全相同的命令。Resume 不會自動申請新 VM，也不能繞過 Colab 的配額或 runtime 期限。
4. 程式會核對來源內容 SHA-256、處理設定、每個 chunk 的 checksum、幀數、FPS 與尺寸，直接從第一個未完成的來源幀繼續。損壞或缺失的 chunk 及其後續片段會重算，不會把壞片段拼入結果。
5. 只有整段預定幀數完成、編碼成功且合併檢查通過後，才產生最終輸出。成功後預設清除 checkpoint；加 `--keep_temp` 可保留，方便自行備份或重做合併。

保留以下條件：

- 使用固定的絕對輸出路徑和 `.mp4` 檔名，不要用日期或自動編號模板，否則下一次可能找到不同 checkpoint。
- 來源內容、模型、解析度、frame range、chunk 大小、FPS 和品質等設定必須相同。不同設定會明確拒絕續跑，不會偷偷混用。要更改參數，請用新的輸出檔名重新開始。
- 搬移資料時，須連同整個隱藏 checkpoint 資料夾一起搬。新版 manifest 使用相對 chunk 檔名，來源路徑可改變，但來源內容不能變。
- 舊版 manifest 未記錄足夠的幀界線和來源資訊，不能安全直接沿用。程式會保留舊檢查點並拒絕使用，請換新輸出檔名重跑。
- 已存在的最終輸出不會被覆寫。若保留了全部 chunk，想重新合併，先移走完成品，再以相同命令執行；不需重新載入模型推論。
- 只有已寫完、驗證且登記進 manifest 的 chunk 可保留。中斷當下的未完成 chunk 會重算。`/content` 隨 VM 回收而消失；Drive 的檔案也應確認同步完成。
- 不要讓兩個程序同時寫入同一個輸出與 checkpoint 資料夾。

#### 音訊與完成檢查

`--keep_audio` 保留來源的第一條音軌，重新編碼為 AAC 192 kb/s；不是所有音軌，也不是 bit-exact 複製。未加此參數且未指定 `--audio` 時，輸出沒有聲音。`--audio path` 可單獨指定音源，不必另加 `--keep_audio`；不存在、無音軌或無法讀取的指定音源會報錯。

使用 `--start_frame`／`--end_frame` 時，來源音訊會按相同時間範圍裁切。音訊較短不會截掉視訊尾端；合併失敗不會自動改成無聲成品。原片本來沒有音軌時，`--keep_audio` 仍可正常產出無聲影片。`--fps` 會改變視訊播放速度，不會對音訊做 time-stretch；要保留原本同步關係，請省略 `--fps`。

完成後可檢查 stream 與全片解碼：

```bash
ffprobe -v error -show_entries \
  stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,duration,sample_rate,channels \
  -of json "/content/drive/MyDrive/FlashVSR/output/video_1080p.mp4"
ffmpeg -v error -xerror \
  -i "/content/drive/MyDrive/FlashVSR/output/video_1080p.mp4" \
  -map 0:v:0 -map '0:a:0?' -f null -
```

視訊幀數應等於選取的來源幀數；未更改 FPS 時，時長應接近來源選取範圍。檢查有音軌不等於確認聲音內容或口型同步，仍應抽聽開頭、中段與結尾。

### CLI Arguments Reference

All arguments map 1:1 with ComfyUI node inputs. Run `python cli_main.py --help` for full details.

#### Required Arguments

| Argument | Description |
| :--- | :--- |
| `--input`, `-i` | Input video file path (e.g., `video.mp4`) |
| `--output`, `-o` | Output video file path (e.g., `upscaled.mp4`) |

#### Pipeline Initialization (from FlashVSRNodeInitPipe)

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` | choice | `FlashVSR-v1.1` | Model version: `FlashVSR`, `FlashVSR-v1.1` |
| `--mode` | choice | `tiny` | Operation mode: `tiny`, `tiny-long`, `full` |
| `--vae_model` | choice | `Wan2.1` | VAE model: `Wan2.1`, `Wan2.2`, `LightVAE_W2.1`, `TAE_W2.2`, `LightTAE_HY1.5` |
| `--force_offload` | flag | `True` | Force offload models to CPU after execution |
| `--no_force_offload` | flag | - | Disable force offloading |
| `--precision` | choice | `auto` | Precision: `fp16`, `bf16`, `auto` |
| `--device` | string | `auto` | Device: `cuda:0`, `cuda:1`, `cpu`, `auto` |
| `--attention_mode` | choice | `sparse_sage_attention` | Attention: `sparse_sage_attention`, `block_sparse_attention`, `flash_attention_2`, `sdpa` |

#### Processing Parameters (from FlashVSRNodeAdv)

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--scale` | int | `2` | Upscaling factor: `2` or `4` |
| `--color_fix` | flag | `True` | Apply wavelet-based color correction |
| `--no_color_fix` | flag | - | Disable color correction |
| `--tiled_vae` | flag | `False` | Enable spatial tiling for VAE decoder |
| `--tiled_dit` | flag | `False` | Enable spatial tiling for DiT |
| `--tile_size` | int | `256` | Tile size for DiT processing (32-1024) |
| `--tile_overlap` | int | `24` | Overlap pixels between tiles (8-512) |
| `--unload_dit` | flag | `False` | Unload DiT before VAE decoding |
| `--sparse_ratio` | float | `2.0` | Sparse attention control (1.5-2.0) |
| `--kv_ratio` | float | `3.0` | Key/Value cache ratio (1.0-3.0) |
| `--local_range` | int | `11` | Local attention window: `9` or `11` |
| `--seed` | int | `0` | Random seed for reproducibility |
| `--frame_chunk_size` | int | `0` | Process N frames at a time (0 = all) |
| `--enable_debug` | flag | `False` | Enable verbose logging |
| `--keep_models_on_cpu` | flag | `True` | Keep models in CPU RAM when idle |
| `--no_keep_models_on_cpu` | flag | - | Keep models in VRAM |
| `--resize_factor` | float | `1.0` | Resize input before processing (0.1-1.0) |

#### Video I/O Parameters

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--fps` | float | input FPS | Output video FPS |
| `--quality` | int | `8` | Encoding quality 0–10; higher is better |
| `--keep_audio` | flag | `False` | Preserve the first source audio track as AAC |
| `--audio` | path | none | Explicit audio source; enables audio muxing |
| `--resume` | flag | `False` | Save and validate resumable chunk checkpoints |
| `--keep_temp` | flag | `False` | Keep checkpoints after successful assembly |
| `--start_frame` | int | `0` | Start frame index (0-indexed) |
| `--end_frame` | int | `-1` | End frame index (-1 = all frames) |
| `--models_dir` | string | `./models` | Custom models directory path |

---

## 🚀 Installation

### Step 1: Install the Node

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/naxci1/ComfyUI-FlashVSR_Stable.git
python -m pip install -r ComfyUI-FlashVSR_Stable/requirements.txt
```

> 📢 **Google Colab & Tesla T4 (Turing, compute capability 7.5)**:
> - Tesla T4 does not support FlashAttention-2 or SageAttention (requires sm >= 8.0). FlashVSR automatically detects T4 GPUs and falls back to PyTorch native `sdpa` attention and `fp16` precision.
> - Simply run `pip install -r requirements.txt` without needing custom wheels.
> - Recommended settings for Colab T4 (15GB VRAM): `mode="tiny"`, `precision="auto"` (or `fp16`), `attention_mode="auto"` (or `sdpa`), `tiled_vae=True`, `tiled_dit=True`.

### Step 2: Download Models

Download the `FlashVSR` folder from [HuggingFace](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1):

```
ComfyUI/models/FlashVSR/
├── LQ_proj_in.ckpt
├── TCDecoder.ckpt
├── diffusion_pytorch_model_streaming_dmd.safetensors
└── Wan2.1_VAE.pth  (or auto-downloads)
```

> 💡 **VAE files auto-download** from HuggingFace if not present. Only the DiT model and other components need manual download.

### Step 3: Custom Model Paths (Optional)

By default, FlashVSR looks for models in `ComfyUI/models/FlashVSR/`. To use a different location (e.g., models on another drive):

1. Edit `model_paths.yaml` in the `ComfyUI-FlashVSR_Stable` directory
2. Set `flashvsr_model_path` to your custom path
3. Restart ComfyUI

**Example configurations:**

```yaml
# Windows (D: drive)
flashvsr_model_path: "D:/AI/Models/FlashVSR"

# Windows (alternative syntax)
flashvsr_model_path: "E:\\ComfyUI\\models\\FlashVSR"

# Linux/Mac
flashvsr_model_path: "/home/user/models/FlashVSR"
flashvsr_model_path: "/mnt/storage/AI/FlashVSR"

# Use default (leave empty)
flashvsr_model_path: ""
```

> 📂 **Auto-Download Support**: If model files don't exist, they will automatically download to the directory specified in `model_paths.yaml`. The custom path will be created if needed.
> 
> **Example**: If you set `flashvsr_model_path: "D:/AI/Models"`, models will automatically download to `D:/AI/Models/FlashVSR/` on first use.

---

## 🖼️ Preview

![Workflow Preview](./workflow/image1.png)

### Sample Workflow

[Download Workflow JSON](./workflow/FlashVSR.json)

---

## 🏷️ Recent Changes

See [CHANGELOG.md](CHANGELOG.md) for full version history.

---

## 🙏 Acknowledgments

- [FlashVSR](https://github.com/OpenImagingLab/FlashVSR) @OpenImagingLab  
- [Sparse_SageAttention](https://github.com/jt-zhang/Sparse_SageAttention_API) @jt-zhang
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) @comfyanonymous
- [Wan2.2](https://github.com/Wan-Video/Wan2.2) @Wan-Video
- [LightX2V](https://github.com/ModelTC/LightX2V) @ModelTC
- [LightX2V Autoencoders](https://huggingface.co/lightx2v/Autoencoders) @lightx2v

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

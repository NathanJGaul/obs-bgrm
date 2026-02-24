# obs-bgrm — Planning Document

**Project:** AI-Powered Background Removal for OBS Studio
**Date:** 2026-02-23
**Stack:** C++ OBS Plugin with in-process ONNX Runtime inference
**License:** GPL-2.0 (matches OBS Studio)

---

## 1. Goal

Build an OBS Studio video filter plugin that:

1. Accepts a **plain-text description** from the user (e.g., "person", "hands and face", "cat on the left") to identify what should be *kept* or *removed*.
2. Uses **GroundingDINO-tiny** (text → bounding boxes) + **MobileSAM** (boxes → pixel mask) running entirely in-process via **ONNX Runtime** — no Python, no separate service, no CUDA required.
3. Replaces the background (or the selected subject) with one of several **replacement modes**: transparent, solid color, blurred original, static image, or another OBS scene/source.

---

## 2. High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        OBS Studio Process                        │
│                                                                  │
│  Video Source ──► [obs-bgrm Filter]  ──────────────────────────► │
│                        │       ▲                                 │
│                   (every N     │ mask texture (gs_texture upload) │
│                    frames)     │                                  │
│                        ▼       │                                  │
│              ┌─────────────────────────┐                         │
│              │   Inference Thread      │                         │
│              │                         │                         │
│              │  GroundingDINO-tiny     │                         │
│              │  (text → boxes)         │                         │
│              │       │                 │                         │
│              │  MobileSAM Encoder      │                         │
│              │  (image → embeddings)   │                         │
│              │       │                 │                         │
│              │  MobileSAM Decoder      │                         │
│              │  (embeddings+boxes → mask)                        │
│              └─────────────────────────┘                         │
│              │   ONNX Runtime C++ API  │                         │
│              │   EP: DirectML / CoreML / CUDA / CPU              │
│              └─────────────────────────┘                         │
│                                                                  │
│              ┌─────────────────────────┐                         │
│              │   Render Thread (GPU)   │                         │
│              │   bgrm.effect (HLSL)    │                         │
│              │   frame + mask → output │                         │
│              └─────────────────────────┘                         │
└──────────────────────────────────────────────────────────────────┘
```

Everything runs inside the OBS process. There is no Python service, no IPC, and no separate process to manage. ONNX Runtime's C++ API loads the models at filter creation and handles inference on a dedicated background thread to avoid blocking the OBS render thread.

---

## 3. Technology Choices

### 3.1 Text → Boxes: GroundingDINO-tiny (ONNX)

- Open-vocabulary object detector: takes a free-text phrase and returns bounding boxes + confidence scores.
- The **tiny** variant is the smallest checkpoint (~170MB), suitable for real-time use.
- A pre-exported ONNX version is published at [`onnx-community/grounding-dino-tiny-ONNX`](https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX) on HuggingFace — no export step required.
- Input: image tensor (1×3×544×960) + tokenized text query.
- Output: bounding boxes with confidence scores and labels.
- Re-run only on text change or as a periodic recovery check (every ~300 frames); boxes are cached between runs.

### 3.2 Boxes → Mask: MobileSAM (ONNX)

- MobileSAM replaces SAM's 611M-parameter ViT-H image encoder with a 5M-parameter TinyViT, shrinking the full pipeline from 615M to **9.66M parameters** — 64× smaller.
- Performance: ~8ms (encoder) + ~4ms (decoder) = **~12ms per image** on GPU.
- ONNX export via `export_onnx_model.py`; a fully-exported version is also available from [`awarebayes/MobileSamONNX`](https://github.com/awarebayes/MobileSamONNX) with no PyTorch dependency.
- Two ONNX artifacts: `mobile_sam_encoder.onnx` and `mobile_sam_decoder.onnx`.
- Input: preprocessed image → embeddings (encoder); embeddings + box prompt → binary mask (decoder).
- The mask decoder is re-run every N frames using cached embeddings when the prompt hasn't changed, making repeated inference very cheap (~4ms).

### 3.3 Cross-Platform Inference: ONNX Runtime + Execution Providers

ONNX Runtime's C++ API (`onnxruntime`) is linked directly into the plugin. The active Execution Provider (EP) is auto-selected at runtime in priority order:

| Execution Provider | Hardware | Platform |
|---|---|---|
| **CUDA EP** | NVIDIA GPU | Windows, Linux |
| **DirectML EP** | Any DirectX 12 GPU (AMD, Intel, NVIDIA, Qualcomm) | Windows |
| **CoreML EP** | Apple Silicon (ANE + GPU), Intel Mac | macOS |
| **CPU EP** | Any x86-64 / ARM CPU | All platforms |

This means the plugin works on AMD GPUs (via DirectML), Apple Silicon (via CoreML), Intel integrated graphics (via DirectML), and CPU-only machines — with no configuration required from the user. The EP selection is shown in the UI as a read-only status field.

### 3.4 OBS Plugin: C++ Video Filter

The plugin registers an `obs_source_info` of type `OBS_SOURCE_TYPE_FILTER` with `OBS_SOURCE_VIDEO | OBS_SOURCE_ASYNC`.

Key OBS APIs:
- `filter_video` callback — on every N frames, queues a copy of the raw frame for the inference thread; always composites using the latest cached mask.
- `obs_source_process_filter_begin` / `obs_source_process_filter_end` — GPU compositing via HLSL effect.
- `obs_properties_*` + Qt6 Widgets — settings panel UI.

### 3.5 Inference Thread & Mask Caching

A single background thread owns the ONNX Runtime sessions and runs inference. The render thread never blocks on AI:

- Render thread: copies frame to a shared buffer, signals inference thread, returns immediately. Uses **last known mask** for compositing.
- Inference thread: reads frame, runs GroundingDINO (if prompt changed) then MobileSAM encoder + decoder, writes result mask to a double-buffered mask texture, signals render thread.
- Double-buffered mask: one texture is "current" for rendering, the other is "pending" for upload. Pointers are swapped atomically after each inference cycle.

### 3.6 Compositing: HLSL Effect Shader

The mask is a single-channel float texture (0 = background, 1 = foreground). The HLSL shader:
1. Samples the original frame texture.
2. Samples the mask texture.
3. Blends with the replacement background using `smoothstep` for soft edges.

Runs entirely on GPU after mask upload.

---

## 4. Background Replacement Modes

| Mode | Implementation |
|---|---|
| **Transparent** | Alpha = mask value; output RGBA with cutout |
| **Solid color** | Fill background with user-chosen color |
| **Blurred background** | Gaussian blur pass on original frame; blend via mask |
| **Static image** | User selects image file; loaded as `gs_texture` |
| **OBS Scene / Source** | Reference another OBS source by name; render to texture as background |
| **Video file** | Load via OBS media source internally; advance per frame |

All modes are implemented as HLSL effect passes. The active mode is selected via a properties dropdown.

---

## 5. User Interface

```
┌─────────────────────────────────────────────┐
│ Text Description                            │
│ ┌─────────────────────────────────────────┐ │
│ │ person                                  │ │
│ └─────────────────────────────────────────┘ │
│                                             │
│ What to do with selection: [Keep ▼]         │
│   (Keep = keep subject, remove background)  │
│   (Remove = remove subject, keep rest)      │
│                                             │
│ Background Replacement: [Blurred ▼]         │
│   > Transparent                             │
│   > Solid color  [color picker]             │
│   > Blurred background  [blur amount]       │
│   > Image file  [file picker]               │
│   > OBS Scene  [scene name dropdown]        │
│   > Video file  [file picker]               │
│                                             │
│ Edge softness:  [slider 0–20px]             │
│ Mask update rate: [Every N frames ▼]        │
│                                             │
│ Inference device: DirectML (AMD Radeon …)   │
│ Model quality: [Balanced ▼]  (future: SAM3) │
└─────────────────────────────────────────────┘
```

**Mask update rate:** The GroundingDINO step only re-runs when the text prompt changes. Between those events, only MobileSAM's lightweight decoder (~4ms) re-runs each inference cycle using cached image embeddings.

**Inference device:** Read-only field showing the auto-selected ONNX Runtime EP and hardware name.

**Model quality:** Locked to "Balanced (MobileSAM)" for the initial release. A future "High Quality (SAM3)" option will appear for users with NVIDIA GPUs and sufficient VRAM.

---

## 6. ONNX Model Files

Three ONNX files are bundled with the plugin installer:

| File | Source | Size (approx) |
|---|---|---|
| `grounding_dino_tiny.onnx` | `onnx-community/grounding-dino-tiny-ONNX` (HuggingFace) | ~170MB |
| `mobile_sam_encoder.onnx` | `awarebayes/MobileSamONNX` or exported from `ChaoningZhang/MobileSAM` | ~22MB |
| `mobile_sam_decoder.onnx` | same | ~17MB |

No HuggingFace access request required (all weights are publicly available). No Python needed at runtime.

---

## 7. Repository Structure

```
obs-bgrm/
├── CMakeLists.txt
├── CMakePresets.json
├── buildspec.json
├── PLANNING.md
├── src/
│   ├── plugin-main.cpp          # obs_module_load, filter registration
│   ├── bgrm-filter.cpp          # obs_source_info implementation, render loop
│   ├── bgrm-filter.h
│   ├── inference/
│   │   ├── inference-thread.cpp # Background inference thread + double-buffer
│   │   ├── inference-thread.h
│   │   ├── bert-tokenizer.cpp   # Self-contained BERT WordPiece tokenizer (~300 lines)
│   │   ├── bert-tokenizer.h
│   │   ├── grounding-dino.cpp   # GroundingDINO ONNX session wrapper
│   │   ├── grounding-dino.h
│   │   ├── mobile-sam.cpp       # MobileSAM encoder+decoder ONNX session wrapper
│   │   └── mobile-sam.h
│   └── shaders/
│       └── bgrm.effect          # HLSL compositing shader
├── data/
│   ├── locale/
│   │   └── en-US.ini
│   └── models/                  # ONNX model files + vocab (downloaded by installer)
│       ├── grounding_dino_tiny.onnx
│       ├── mobile_sam_encoder.onnx
│       ├── mobile_sam_decoder.onnx
│       └── vocab.txt            # bert-base-uncased vocab (~900KB, Apache-2.0)
└── installer/
    └── download-models.ps1      # Downloads ONNX weights from HuggingFace/GitHub
```

---

## 8. Phased Implementation Plan

### Phase 1 — Foundation
- [ ] Rename plugin: update `buildspec.json` (name, author, version), rename `plugin-main.c` → `plugin-main.cpp`, update CMakeLists.
- [ ] Enable `ENABLE_FRONTEND_API`, `ENABLE_QT` in CMake and CMakePresets.
- [ ] Register a basic pass-through video filter (`obs_source_info` with `filter_video` returning frame unchanged).
- [ ] Confirm plugin builds and loads in OBS.

### Phase 2 — Tokenizer + ONNX Runtime Integration
- [ ] Add ONNX Runtime as a CMake dependency (via `find_package` or FetchContent; use the OBS pre-built deps where possible).
- [ ] Implement `bert-tokenizer.cpp`: WordPiece tokenizer loading `vocab.txt`, producing `input_ids`, `attention_mask`, `token_type_ids`, `position_ids`, `text_token_mask` tensors padded to length 256.
- [ ] Unit-test tokenizer: verify "person ." tokenizes identically to HuggingFace `bert-base-uncased` output.
- [ ] Write `grounding-dino.cpp`: load `grounding_dino_tiny.onnx`, tokenize a test prompt via `BertTokenizer`, run inference on a test image, validate bounding box outputs.
- [ ] Write `mobile-sam.cpp`: load encoder + decoder ONNX files, run inference with a box prompt, validate binary mask output.
- [ ] Test EP auto-selection (DirectML / CUDA / CPU) on available hardware.
- [ ] Download ONNX model files + `vocab.txt` and place in `data/models/`.

### Phase 3 — Inference Thread & Mask Pipeline
- [ ] Implement `inference-thread.cpp`: background thread owning both ONNX sessions.
- [ ] Implement double-buffered mask texture (CPU-side ping-pong buffers, atomic pointer swap).
- [ ] Connect `filter_video` to queue frames to the inference thread every N frames.
- [ ] Verify mask arrives back and is usable (log dimensions and value range).

### Phase 4 — GPU Compositing
- [ ] Upload mask buffer as `gs_texture` on the OBS render thread.
- [ ] Write `bgrm.effect` HLSL: sample source texture + mask → transparent alpha output.
- [ ] Hook `video_render` to call `obs_source_process_filter_begin/end` with the effect.
- [ ] Confirm live transparent cutout works end-to-end.

### Phase 5 — Background Replacement Modes
- [ ] Extend HLSL effect with all replacement modes (shader branches or separate passes).
- [ ] Image file mode: `gs_image_file` load + file picker property.
- [ ] Blurred background mode: two-pass render (blur pass → composite pass).
- [ ] OBS scene/source mode: `obs_source_get_ref` by name → render to texture.
- [ ] Video file mode: internal OBS media source wrapper.

### Phase 6 — UI & Properties Panel
- [ ] Full properties panel (text input, keep/remove toggle, background mode dropdown, edge softness slider, mask update rate dropdown).
- [ ] Inference device read-only status field (EP name + hardware).
- [ ] "Re-detect" button: forces a GroundingDINO re-run on the next frame.
- [ ] Locale strings in `data/locale/en-US.ini`.

### Phase 7 — Packaging & Distribution
- [ ] `installer/download-models.ps1`: downloads ONNX weights from HuggingFace/GitHub into `data/models/` at install time.
- [ ] CMake install rules to place models, plugin DLL, and ONNX Runtime DLLs in the correct OBS plugin directories.
- [ ] GitHub Actions CI: Windows x64 build + model download validation.
- [ ] Linux and macOS CI builds (CoreML EP on macOS, CPU EP on Linux as baseline).

### Future — SAM3 High-Quality Mode
- [ ] Add `sam3.cpp` ONNX session wrapper once SAM3 ONNX export becomes available.
- [ ] Auto-detect NVIDIA GPU + sufficient VRAM at startup; expose "High Quality (SAM3)" option in the Model Quality dropdown.
- [ ] SAM3 mode runs via its own inference thread path alongside the MobileSAM path.

---

## 9. Performance Targets

| Metric | Target |
|---|---|
| Inference latency — GPU, encode cycle | ~12–30ms (encoder + decoder; triggered on change or ceiling) |
| Inference latency — GPU, cached cycle | ~4ms (decoder only; typical for static webcam scene) |
| Expected average GPU inference latency | ~5–6ms (80–90% cached cycles on typical webcam) |
| Inference latency — CPU fallback | <500ms per cycle (acceptable for low-rate updates) |
| Mask update rate default | Every 5 frames at 30fps (~6 updates/sec) |
| GroundingDINO re-run frequency | On text change only + every ~300 frames recovery |
| OBS frame drop on inference timeout | 0 — reuse last mask |
| VRAM (DirectML / CUDA) | <1GB |
| RAM (CPU EP) | <500MB |
| Minimum GPU | Any DirectX 12-capable GPU (Windows); any Mac (CoreML) |

---

## 10. Key Dependencies & Licenses

| Dependency | License | Notes |
|---|---|---|
| OBS Studio (libobs) | GPL-2.0 | Plugin must be GPL-2.0 |
| ONNX Runtime | MIT | C++ API; no Python required at runtime |
| MobileSAM | Apache-2.0 | ChaoningZhang/MobileSAM; ONNX weights ~39MB total |
| GroundingDINO | Apache-2.0 | IDEA Research; ONNX weights ~170MB |
| bert-base-uncased vocab.txt | Apache-2.0 | From `google-bert/bert-base-uncased` on HuggingFace; ~900KB |
| DirectML | MIT | Bundled with ONNX Runtime on Windows |
| Qt6 | LGPL-3.0 | OBS pre-built dep |
| SAM3 *(future)* | Apache-2.0 | Meta AI; CUDA 12.6+ only; opt-in for NVIDIA users |

---

## 11. Open Questions

1. ~~**GroundingDINO text tokenization in C++**~~ **RESOLVED — Self-contained BertTokenizer**

   GroundingDINO-tiny ONNX requires pre-tokenized inputs (ONNX cannot accept raw strings): `input_ids`, `attention_mask`, `token_type_ids`, `position_ids`, and `text_token_mask` — all int64/bool tensors of shape `[B, 256]`.

   **Decision: implement a self-contained ~300-line C++17 `BertTokenizer` class and bundle `bert-base-uncased/vocab.txt` (~900KB) alongside the ONNX models.**

   The algorithm is fully specified and deterministic:
   1. Lowercase input + strip Unicode accents
   2. Split on whitespace and punctuation
   3. WordPiece lookup against `vocab.txt` (107K tokens)
   4. Prepend `[CLS]` (101), append `[SEP]` (102), pad to 256 with `[PAD]` (0)
   5. Build `attention_mask` (1 for real tokens, 0 for pad), zero-fill `token_type_ids` and `position_ids`

   Our inputs ("person", "cat on the left", etc.) will never exceed ~15 tokens, so rare edge cases (very long text, non-Latin scripts) are out of scope for v1.

   **Files added:**
   - `src/inference/bert-tokenizer.cpp` + `bert-tokenizer.h`
   - `data/models/vocab.txt` (bundled, from `bert-base-uncased`)

   **Upgrade path:** If full HuggingFace tokenizer parity is ever needed (e.g. multilingual prompts), drop in [`mlc-ai/tokenizers-cpp`](https://github.com/mlc-ai/tokenizers-cpp) — same output tensor format, no other changes required. Ruled out for v1 due to mandatory Rust toolchain build dependency.

2. ~~**MobileSAM encoder caching**~~ **RESOLVED — Downsampled MAD heuristic + forced ceiling**

   The MobileSAM encoder (~8ms) produces image embeddings that can be reused across many decoder calls (~4ms each). Reusing cached embeddings on static scenes yields a **3× speedup** per inference cycle (4ms vs 12ms). This is the encoder-reuse design the original SAM paper explicitly intended.

   **Decision: compute Mean Absolute Difference (MAD) on a 64×64 downsampled grayscale version of the frame. If MAD is below a threshold, skip the encoder and reuse the cached embedding.**

   Per-cycle logic in the inference thread:
   ```
   float mad = compute_mad(downsample_gray(current, 64, 64),
                           downsample_gray(last_encoded, 64, 64));

   bool prompt_changed = (current_prompt != last_encoded_prompt);
   bool scene_changed  = (mad > MAD_THRESHOLD);   // 0.04 normalized ≈ 10/255
   bool cache_stale    = (cycles_since_encode > MAX_ENCODE_INTERVAL); // 30 cycles

   if (prompt_changed || scene_changed || cache_stale) {
       if (prompt_changed) run_grounding_dino();
       run_encoder();
       cycles_since_encode = 0;
   }
   run_decoder(); // always runs
   ```

   **Why downsampled MAD and not SSIM or full-res MAD?**
   - Full-resolution MAD at 1080p: ~2M pixel comparisons — could cost more than the 8ms it saves.
   - SSIM: windowed computation, 5–10ms — again exceeds the gain.
   - 64×64 downsampled grayscale MAD: 4,096 comparisons, <0.1ms on CPU. Runs on the inference thread concurrently with the GPU decoder session, adding zero net latency.

   **Constants (named, tunable):**
   - `MAD_THRESHOLD = 0.04f` (~10/255 uint8) — established in video coding literature; ignores sensor noise and minor lighting flicker, triggers on real subject motion.
   - `MAX_ENCODE_INTERVAL = 30` inference cycles — hard freshness ceiling (~5 seconds at the default 5-frame mask update rate at 30fps). Prevents silent drift if the heuristic misses a slow change.

   **Expected encoder skip rate for a typical webcam scene:** 80–90% of inference cycles, reducing average cycle time from ~12ms to ~5–6ms.

   **Files affected:**
   - `src/inference/inference-thread.cpp`: add `compute_mad()`, `downsample_gray()`, and the two-level encode/decode decision logic.

3. ~~**Multi-subject descriptions**~~ **RESOLVED — Auto-normalize prompt, one decoder call per box, bitwise OR union**

   **GroundingDINO prompt format:** The model requires period-separated subjects: `"person . laptop ."`. Users will type naturally ("person and laptop"), so the plugin normalizes the input before tokenization.

   **Normalization rule (applied in `BertTokenizer` or `GroundingDino` wrapper before tokenization):**
   ```
   "person and laptop"  →  "person . laptop ."
   "person, cat"        →  "person . cat ."
   "person & laptop"    →  "person . laptop ."
   "person"             →  "person ."          (single subject, trailing period still required)
   ```
   Replace ` and `, `,`, and `&` with ` . `; append a final ` .` if not already present. Strip extra whitespace. Show the normalized form as hint text below the input field so the user can see what was actually sent.

   **Character budget:** GroundingDINO's text input is capped at 256 BERT tokens (matching the `input_ids` tensor shape). With `[CLS]` + `[SEP]` overhead and ~3–5 tokens per subject, the practical limit is roughly 10–15 distinct subjects. For a manually typed prompt this is never a real constraint; a UI tooltip can suggest ≤5 subjects for best accuracy.

   **Known issue — concept bleed:** GroundingDINO can merge adjacent category labels into combined strings (e.g. `"glass oil"` instead of separate `"glass"` and `"oil"` detections). The Python API fix (`remove_combined=True`) is not available in the ONNX graph. Mitigation in C++ post-processing: after receiving output boxes, discard any box whose predicted label string contains a space — it matched across two categories and is unreliable.

   **MobileSAM multi-box decoding:** SAM's decoder is designed for single-prompt-per-call interactions. For N detected boxes, run the decoder **N times**, reusing the cached encoder embedding on each call, producing one binary mask per box.

   ```
   encoder_embedding = run_encoder(frame);          // once, ~8ms (or cached)
   masks = [];
   for box in grounding_dino_boxes:
       mask = run_decoder(encoder_embedding, box);  // ~4ms each
       masks.push(mask);
   final_mask = bitwise_OR(masks);                  // union
   if (mode == REMOVE) final_mask = invert(final_mask);
   ```

   **Cost scaling:** 1 subject → ~4ms decoder; 2 subjects → ~8ms; 5 subjects → ~20ms. All still cheaper than one additional encoder run (~8ms). Consistent with the overall performance targets.

   **Files affected:**
   - `src/inference/grounding-dino.cpp`: add `normalize_prompt()` helper; add combined-label post-processing filter on output boxes.
   - `src/inference/mobile-sam.cpp`: decoder wrapper loops over box list, accumulates masks, returns union.
   - `src/bgrm-filter.cpp`: pass normalized prompt string back to UI hint label.

4. ~~**ONNX Runtime bundling on Windows**~~ **RESOLVED — CMake FetchContent prebuilt binaries, DLLs in plugin subfolder**

   **Static linking is not fully viable.** ONNX Runtime's core can be statically linked via the third-party [`onnxruntime-static-win`](https://github.com/umireon/onnxruntime-static-win) build (the approach used by `obs-backgroundremoval`), but `DirectML.dll` is a hard runtime dependency — the ORT maintainers closed static DirectML linking as "not planned". At minimum, `DirectML.dll` must always be shipped as a dynamic library.

   **Don't rely on OBS pre-built deps or the user's system.** Windows ships a stale `DirectML.dll` in `system32` that conflicts with the version ORT requires. We cannot assume the user has `obs-backgroundremoval` installed (and even if they do, their DLL versions may differ from ours).

   **Decision: CMake `FetchContent_Declare` downloads official Microsoft prebuilt ORT binaries from GitHub Releases at build time. Three DLLs are placed in the plugin's own subdirectory and loaded via `AddDllDirectory` at plugin load time.**

   **DLLs to ship (Windows x64, ~10MB total):**
   | DLL | Source | Size (approx) |
   |---|---|---|
   | `onnxruntime.dll` | `microsoft/onnxruntime` GitHub Releases | ~7MB |
   | `onnxruntime_providers_shared.dll` | same | ~1MB |
   | `DirectML.dll` | `Microsoft.AI.DirectML` NuGet or GitHub | ~2MB |

   **Directory layout on the user's machine:**
   ```
   OBS/obs-plugins/64bit/
       obs-bgrm.dll              ← plugin
   OBS/obs-plugins/64bit/obs-bgrm/
       onnxruntime.dll           ← side-by-side, isolated from other plugins
       onnxruntime_providers_shared.dll
       DirectML.dll              ← overrides system32 stale version
   ```

   **Why a plugin subfolder?** If `obs-backgroundremoval` is also installed, it ships the same DLLs. Placing them in a shared directory (e.g. `obs-plugins/64bit/`) risks version conflicts between plugins. A subfolder makes each plugin's runtime fully isolated. The plugin calls `AddDllDirectory` in `obs_module_load()` before any ORT session is created so Windows resolves ORT's imports from the correct path.

   **CMake wiring (in `CMakeLists.txt`):**
   ```cmake
   FetchContent_Declare(onnxruntime
     URL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-win-x64-${ORT_VERSION}.zip"
     URL_HASH SHA256=<hash>
   )
   FetchContent_MakeAvailable(onnxruntime)
   # copy DLLs to build output and install them into obs-bgrm/ subfolder
   ```

   **macOS / Linux:** Not affected by this decision — see Open Question 5. CoreML EP on macOS and CUDA/CPU on Linux have separate deployment paths.

   **Files affected:**
   - `CMakeLists.txt`: add FetchContent block for ORT, install rules for DLLs into `obs-bgrm/` subfolder.
   - `src/plugin-main.cpp`: call `AddDllDirectory(plugin_subfolder_path)` at the top of `obs_module_load()`.

5. **macOS / Linux priority**: DirectML is Windows-only. CoreML EP works on macOS. Linux gets CUDA or CPU. Verify CoreML EP export path for both MobileSAM and GroundingDINO models.

6. **SAM3 ONNX availability**: SAM3 does not currently document ONNX export. The future high-quality mode is blocked on this. Monitor the SAM3 repository for ONNX support.

---

## 12. References

- [OBS Plugin Template](https://github.com/obsproject/obs-plugintemplate)
- [OBS Studio Plugin API Docs](https://obsproject.com/docs/)
- [MobileSAM](https://github.com/ChaoningZhang/MobileSAM)
- [MobileSamONNX](https://github.com/awarebayes/MobileSamONNX)
- [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- [grounding-dino-tiny-ONNX (HuggingFace)](https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX)
- [ONNX Runtime DirectML EP Guide (AMD GPUOpen)](https://gpuopen.com/learn/onnx-directlml-execution-provider-guide-part1/)
- [ONNX Runtime CoreML EP](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
- [bert-base-uncased vocab.txt](https://huggingface.co/google-bert/bert-base-uncased) — bundled vocabulary file for BertTokenizer
- [mlc-ai/tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp) — upgrade path if full HF tokenizer parity is needed
- [obs-backgroundremoval](https://github.com/obs-backgroundremoval/obs-backgroundremoval) — prior art using ONNX Runtime in OBS
- [Segment Anything 3 (SAM3)](https://github.com/facebookresearch/sam3) — future high-quality mode

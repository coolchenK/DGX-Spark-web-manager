# Qwen Image 2.1 Turbo NVFP4 on DGX Spark

The image studio supports both NitroFusion2 Q4_K_M (text-to-image) and this
Qwen Image 2.1 Turbo runtime (text-to-image and reference-image editing).
Selecting **切换并启动** stops other managed image runtimes before starting the
selected deployment. It keeps their deployment records and model files, and
does not stop language models. Switching is refused while image jobs are active.

## Pinned recipe

- Model: [abenzerps/Qwen-Image-2.1-Turbo-Quantized](https://huggingface.co/abenzerps/Qwen-Image-2.1-Turbo-Quantized), revision `24d33ddeffd21374e8b04a84f93eb73a645fc74e`.
- Diffusion: `qwen-image-2.1-turbo-NVFP4.safetensors` (4.20 GB).
- Text/vision encoder: `text_encoders/qwen3vl_8b_int8_convrot.safetensors` (9.35 GB).
- VAE: `vae/qwen_image_2.1_vae_bf16.safetensors` (0.68 GB).
- ComfyUI `989d93d0d968e704c589ce0146bb18c77f6b50cc` (0.45.0), comfy-kitchen 0.2.41,
  PyTorch 2.13.0 CUDA 13.0, aarch64 / NVIDIA GB10.
- Native NVFP4 operations; no conversion of the diffusion checkpoint to BF16.
- Euler, CFG 1, batch 1, exactly eight steps:
  `1, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0`.
- Official Qwen Image 2.1 cache settings `auto/default`; no prompt enhancer.

The NVFP4 file is ComfyUI's quantization format, not a Diffusers ModelOpt
checkpoint. The panel's runtime adapter selects the dedicated ComfyUI worker.
Its HTTP API is accessible only on container loopback; the panel-facing wrapper
requires the existing image-runtime bearer token. Custom and partner nodes are disabled.

## Build

From this directory, fetch the pinned source and copy the shared request schema:

```sh
curl -fL https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/989d93d0d968e704c589ce0146bb18c77f6b50cc -o comfy.tar.gz
cp ../../../backend/app/image_schema.py image_schema.py
docker build -t dgx-local/qwen-image-turbo:1.0.0-cu130 .
```

The base image is the existing CUDA 13.0 image runtime; dependencies and GPU
libraries are shared by Docker layers. Download only the three files above plus
the card/license/checksums. The panel downloader uses three parallel files with
16 HTTP connections per file and supports resuming. Verify all three files
against the repository's `SHA256SUMS` before deployment.

Create a managed `viggle` deployment using this runtime image and the downloaded
snapshot directory. Use concurrency 1 and let the panel allocate its port.
The image-generation queue handles multiple submissions serially. The image
adapter validates the required files and selects the correct entrypoint.

## Usage and memory

The page exposes **文生图** and **图生图**, seed, output resolution and aspect
ratio. Qwen uses the fixed recommended eight-step schedule. Editing accepts up
to three PNG/JPEG/WebP references, each at most 16 MiB and 20 megapixels.
Automatic output aspect follows the first reference. Other aspect ratios resize
and pad the first reference without cropping; its latent dimensions match the
requested output to avoid spatial shifts. References reach both the vision
encoder and the diffusion model's reference-latent conditioning.

The worker reuses model loaders between jobs, retains only the current workflow
cache, and removes temporary reference/output files and ComfyUI history after
the panel has received the result. Cancelled requests interrupt their specific
ComfyUI job. The image studio retains the generated PNG in its normal history.

Before each generation, the worker checks host `MemAvailable`, loaded GPU
allocations, weights, output area and reference count. The system reserve is
1 GiB. Higher resolutions or several references may be rejected when another
large model is resident. This estimate is a preflight check, not an OS memory
reservation.

## Validation

Backend tests cover per-model sampling settings, rejecting unsupported Nitro
editing, refusing switches during generation, and stop-before-start without
touching language models. Runtime tests cover official sampling and reference
geometry. Frontend tests cover Nitro/Qwen defaults and the editing upload entry.

On the DGX Spark, all three downloaded SHA256 values matched. Live panel API
tests generated 832×1248 text-to-image, edited a red teapot to blue with the same
geometry, and generated 1536×1536 output. These ran alongside Ornith 122B.
Native NVFP4 support and actual quantized model loading were verified in logs.
Browser tests exercised reference upload, per-model mode switching and actual
generation submissions. With model reuse enabled, a warm 1024×1024 text-to-image
request completed in 7.33 seconds; this is one sample, not a general benchmark.
A cold single-reference edit took 91.69 seconds including model loading.
Switching to NitroFusion2 and back was tested, with both deployment IDs retained.
A two-reference edit also succeeded at custom 512×512 output. At the final check,
the image runtime used approximately 13.8 GiB of GPU unified memory; NitroFusion2
was stopped and Ornith remained healthy.
Chinese text remains model-generated and must be checked in the output.

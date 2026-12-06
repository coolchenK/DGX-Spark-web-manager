"""Official Qwen Image 2.1 Turbo sampling graph, without prompt rewriting."""

SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0]


def build_workflow(prompt, width, height, seed, references, output_prefix):
    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    graph = {
        "model": node("UNETLoader", unet_name="qwen-image-2.1-turbo-NVFP4.safetensors", weight_dtype="default"),
        "clip": node("CLIPLoader", clip_name="qwen3vl_8b_int8_convrot.safetensors", type="qwen_image", device="default"),
        "vae": node("VAELoader", vae_name="qwen_image_2.1_vae_bf16.safetensors"),
        "text": node("TextEncodeQwenImage21", clip=["clip", 0], prompt=prompt,
                     negative_prompt="", vae=["vae", 0], resolution=0),
        "cache": node("QwenImage21Cache", model=["model", 0], device="auto", dtype="default"),
        "guider": node("CFGGuider", model=["cache", 0], positive=["text", 0], negative=["text", 1], cfg=1.0),
        "sigmas": node("ManualSigmas", sigmas=", ".join(str(x) for x in SIGMAS)),
        "sampler": node("KSamplerSelect", sampler_name="euler"),
        "noise": node("RandomNoise", noise_seed=seed),
        "latent": node("EmptyLatentImage", width=width, height=height, batch_size=1),
        "sample": node("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0],
                       sampler=["sampler", 0], sigmas=["sigmas", 0],
                       latent_image=["text", 2] if references else ["latent", 0]),
        "decode": node("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "output": node("SaveImage", images=["decode", 0], filename_prefix=output_prefix),
    }
    for i, filename in enumerate(references, 1):
        graph[f"ref{i}"] = node("LoadImage", image=filename)
        graph["text"]["inputs"][f"images.image_{i}"] = [f"ref{i}", 0]
    return graph

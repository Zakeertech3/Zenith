import os
import time
from typing import Any, Optional

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

import gradio as gr
import spaces
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "allenai/Molmo3-8B"
MAX_IMAGE_SIDE = 1280

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    max_crops=8,
)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    low_cpu_mem_usage=True,
).eval()


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def unwrap_items(val: Any) -> list:
    if not isinstance(val, list) or len(val) == 0:
        return []
    if len(val) == 1 and isinstance(val[0], list):
        return val[0]
    return val


def normalize_elements(elements: list, width: int, height: int) -> dict:
    camera = {"hfov": 60.0, "vfov": round(60.0 * (height / max(width, 1)), 2), "predicted": False}
    boxes_3d = []
    points_3d = []
    points_normal = []

    for el in elements:
        el_type = el.get("type")
        label = el.get("label") or ""

        if el_type == "camera":
            fovs = unwrap_items(el.get("fovs"))
            if fovs:
                pair = fovs[0] if isinstance(fovs[0], list) else fovs
                if len(pair) >= 2:
                    camera = {
                        "hfov": round(float(pair[0]), 2),
                        "vfov": round(float(pair[1]), 2),
                        "predicted": True,
                    }

        elif el_type == "boxes_3d":
            pts = unwrap_items(el.get("points"))
            depths = unwrap_items(el.get("depth"))
            sizes = unwrap_items(el.get("sizes"))
            rotations = unwrap_items(el.get("rotations"))
            centers = unwrap_items(el.get("centers"))
            count = max(len(centers), len(sizes), len(pts))
            for i in range(count):
                pt = pts[i] if i < len(pts) else None
                d = depths[i] if i < len(depths) else None
                if isinstance(d, list) and d:
                    d = d[0]
                sz = sizes[i] if i < len(sizes) else None
                rot = rotations[i] if i < len(rotations) else None
                ctr = centers[i] if i < len(centers) else None
                boxes_3d.append(
                    {
                        "label": label or "object",
                        "point_2d": pt,
                        "depth": round(float(d), 3) if d is not None else None,
                        "center_3d": ctr,
                        "size": sz,
                        "rotation": rot,
                    }
                )

        elif el_type == "points_3d":
            pts = unwrap_items(el.get("points"))
            depths = unwrap_items(el.get("depth"))
            for i in range(len(pts)):
                d = depths[i] if i < len(depths) else None
                if isinstance(d, list) and d:
                    d = d[0]
                points_3d.append(
                    {
                        "label": label or "point",
                        "point_2d": pts[i],
                        "depth": round(float(d), 3) if d is not None else None,
                    }
                )

        elif el_type == "points_normal":
            pts = unwrap_items(el.get("points"))
            norms = unwrap_items(el.get("normals"))
            for i in range(len(pts)):
                n = norms[i] if i < len(norms) else None
                points_normal.append(
                    {
                        "label": label or "surface",
                        "point_2d": pts[i],
                        "normal": n,
                    }
                )

    return {
        "camera": camera,
        "boxes_3d": boxes_3d,
        "points_3d": points_3d,
        "points_normal": points_normal,
    }


def prepare_image(image: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(image).convert("RGB")
    w, h = img.size
    if max(w, h) > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return img


def build_prompt(
    mode: str,
    target: str,
    point_x: Optional[float],
    point_y: Optional[float],
) -> str:
    clean_target = (target or "").strip() or "objects"
    if mode == "boxes3d":
        return f"Find the 3D boxes for {clean_target}."
    if mode == "depth":
        if point_x is not None and point_y is not None and point_x >= 0 and point_y >= 0:
            return f"What is the depth at ({point_x:.1f}, {point_y:.1f})?"
        return f"Point to the {clean_target} and give the depth at each point."
    if mode == "normals":
        if point_x is not None and point_y is not None and point_x >= 0 and point_y >= 0:
            return f"What is the surface normal at ({point_x:.1f}, {point_y:.1f})?"
        return f"Point to the {clean_target} and give the surface normal at each point."
    raise ValueError(f"Unsupported mode: {mode}")


@spaces.GPU(duration=90)
def inspect(
    image: Image.Image,
    mode: str = "boxes3d",
    target: str = "cars",
    point_x: float = -1.0,
    point_y: float = -1.0,
) -> dict:
    if image is None:
        return {"error": "No image provided."}

    t0 = time.time()
    img = prepare_image(image)
    width, height = img.size

    if next(model.parameters()).device.type != "cuda":
        model.to("cuda")

    px = point_x if point_x is not None and point_x >= 0 else None
    py = point_y if point_y is not None and point_y >= 0 else None
    prompt = build_prompt(mode, target, px, py)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text_prompt],
        images=[img],
        return_tensors="pt",
    )
    inputs = {
        k: v.to("cuda") if hasattr(v, "to") else v
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            return_dict_in_generate=True,
        )

    generated_ids = out.sequences[:, inputs["input_ids"].shape[1] :]
    text = processor.decode(generated_ids[0], skip_special_tokens=True)
    results = processor.post_process_grounding(
        generated_ids,
        out.grounding,
        inputs,
        target_sizes=[[(height, width)]],
    )
    raw_elements = to_jsonable(results[0] if results else [])
    parsed = normalize_elements(raw_elements, width, height)

    return {
        "mode": mode,
        "image_size": {"width": width, "height": height},
        "prompt": prompt,
        "latency_ms": round((time.time() - t0) * 1000, 1),
        "text": text,
        **parsed,
        "raw_elements": raw_elements,
    }


demo = gr.Interface(
    fn=inspect,
    inputs=[
        gr.Image(type="pil", label="Image"),
        gr.Radio(["boxes3d", "depth", "normals"], value="boxes3d", label="Mode"),
        gr.Textbox(value="cars", label="Target"),
        gr.Number(value=-1, label="Point X"),
        gr.Number(value=-1, label="Point Y"),
    ],
    outputs=gr.JSON(label="Result"),
    title="Zenith API",
    api_name="inspect",
)

if __name__ == "__main__":
    demo.launch()

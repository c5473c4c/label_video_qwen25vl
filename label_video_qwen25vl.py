#!/usr/bin/env python3
"""
label_video_qwen25vl.py
---------------------------------
Proof-of-concept: run Qwen2.5-VL-3B-Instruct locally to label a video into structured JSON.

Usage:
  python label_video_qwen25vl.py --video my_clip.mp4 --out labels.json

Tips:
  • If decord fails to install on macOS/Windows, this script will still work by falling back
    to torchvision for video IO (provided by qwen-vl-utils). You can force a backend via:
      export FORCE_QWENVL_VIDEO_READER=torchvision   # or: decord
  • On GPUs with limited memory, reduce --fps and --max-pixels.
  • For long videos, start with short clips (30–60s) to verify everything.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

DEFAULT_PROMPT = """\
You are a precise video labeling assistant. Return ONLY valid JSON (no code fences).
Follow this schema strictly:

{
  "video_id": "<basename of file>",
  "segments": [
    {
      "start_s": <float>,
      "end_s": <float>,
      "scene": "<short noun phrase>",
      "actions": ["<verb>", "..."],
      "objects": [
        {"name": "<object>", "bbox": [x1, y1, x2, y2], "conf": <0..1>}
      ],
      "speech_summary": "<one sentence if speech is present, else empty string>",
      "ocr": ["<on-screen text>", "..."],
      "tags": ["<keyword>", "..."]
    }
  ]
}

Rules:
- Segment the timeline into ~10–15s chunks and cover the full clip.
- If unsure about a field, leave it empty or use [].
- Bounding boxes: normalized floats 0–1 in [x1, y1, x2, y2] image coordinates.
- Be concise and consistent.
"""

def extract_first_json(text: str) -> Dict[str, Any]:
    """Extract the first top-level JSON object from the text."""
    import re
    # Try a quick parse first
    try:
        return json.loads(text)
    except Exception:
        pass
    # Fallback: find first {...} block heuristically
    m = re.search(r'\{.*\}', text, flags=re.DOTALL)
    if not m:
        raise ValueError("No JSON object found in model output.")
    snippet = m.group(0)
    return json.loads(snippet)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, help="Path to a local video file (e.g., .mp4).")
    p.add_argument("--out", default="labels.json", help="Output JSON path.")
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct", help="HF model id.")
    p.add_argument("--fps", type=float, default=0.5, help="Sample FPS for decoding (lower = faster/cheaper).")
    p.add_argument("--max-pixels", type=int, default=240*320, help="Per-frame size budget in pixels (height*width).")
    p.add_argument("--max-new-tokens", type=int, default=512, help="Decoder max_new_tokens.")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (0.0–1.0).")
    p.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Labeling prompt (JSON-only).")
    args = p.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")

    # Optional: force a specific video reader (torchvision|decord)
    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "torchvision")

    print(f"Loading model: {args.model}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.float16,  # Force FP16 to reduce memory
        device_map="auto",
        low_cpu_mem_usage=True,  # Enable low memory mode
        # Uncomment if you have flash-attn-2 installed and want speedups:
        # attn_implementation="flash_attention_2",
    )
    processor = AutoProcessor.from_pretrained(args.model)

    # Build messages: local file URL + decoding hints
    file_uri = video_path.as_uri()
    user_content = [
        {
            "type": "video",
            "video": file_uri,
            # qwen-vl-utils will respect these for sampling/resize
            "fps": args.fps,
            "max_pixels": int(args.max_pixels),
        },
        {"type": "text", "text": args.prompt},
    ]
    messages = [
        {"role": "user", "content": user_content},
    ]

    # Tokenize + create vision inputs
    print("Preparing inputs & decoding frames...")
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    # Move to the same device as the model's first param shard
    device = next(model.parameters()).device
    inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

    # Generate
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature)
    print(f"Generating with {gen_kwargs} ...")
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **gen_kwargs)

    # Strip the prompt tokens from the output
    prompt_len = inputs["input_ids"].shape[1]
    trimmed = generated_ids[:, prompt_len:]
    output_text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    # Enforce JSON
    try:
        data = extract_first_json(output_text)
    except Exception as e:
        print("Raw model output:\n", output_text[:1000])
        raise SystemExit(f"Failed to parse JSON from model output: {e}")

    # Add a fall-back video_id if model didn't fill it
    data.setdefault("video_id", video_path.stem)

    out_path = Path(args.out).expanduser().resolve()
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote: {out_path}")

if __name__ == "__main__":
    main()
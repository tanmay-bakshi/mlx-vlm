"""
Batched multimodal generation demo for SmolDocling over a folder of images.

This script loads the hardcoded model ``ds4sd/SmolDocling-256M-preview-mlx-bf16``,
discovers image files within a directory, groups them into batches,
generates outputs in batched KV-cache-enabled inference, and writes each
sample's text output into a ``.txt`` file under the selected output directory.

:param --images-dir: Path to a folder containing images (non-recursive).
:param --batch-size: Number of images per batch.
:param --output-dir: Directory to write per-sample outputs.
:param --prompt: Optional prompt string (same for all samples).
:param --max-tokens: Maximum number of new tokens to generate per sample.
:param --temperature: Decoding temperature; use 0.0 for greedy.
:returns: Writes ``.txt`` files per image to ``--output-dir`` and prints progress.
"""

from __future__ import annotations

import argparse
import os
import traceback
from pathlib import Path
from typing import Any, List

import mlx.core as mx

from mlx_vlm.generate import GenerationResult, generate, generate_batched
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load
from tqdm import tqdm


MODEL_ID: str = "ds4sd/SmolDocling-256M-preview-mlx-bf16"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    :returns: The parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Batched demo: run SmolDocling VLM on a list of images and save outputs."
        )
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        required=True,
        help="Directory containing image files (non-recursive).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of images to process per batch.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="build/batched_outputs",
        help="Directory to write per-image output .txt files.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Convert this page to docling."
        ),
        help="Prompt string to use for all images.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum number of new tokens to generate per sample.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Decoding temperature; 0.0 performs greedy decoding.",
    )
    return parser.parse_args()


def ensure_dir_exists(path: str) -> None:
    """Validate that the provided directory exists.

    :param path: Filesystem path to a directory.
    :except FileNotFoundError: If the directory does not exist.
    :except NotADirectoryError: If the path is not a directory.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Directory not found: {path}")
    if not os.path.isdir(path):
        raise NotADirectoryError(f"Expected a directory: {path}")


def list_images_in_dir(path: str) -> List[str]:
    """List image files in a directory (non-recursive).

    :param path: Directory path.
    :returns: Sorted list of image file paths.
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}
    files = [
        os.path.join(path, f)
        for f in sorted(os.listdir(path))
        if os.path.splitext(f)[1].lower() in exts
    ]
    return files


def build_batched_prompts(
    base_prompt: str,
    num_images_per_sample: List[int],
    *,
    model_config: Any,
    processor: Any,
) -> List[str]:
    """Apply the chat template per sample, accounting for image counts.

    :param base_prompt: The user prompt string.
    :param num_images_per_sample: Number of images for each sample in the batch.
    :param model_config: The model configuration (for template selection).
    :returns: List of formatted prompts, one per sample.
    """
    prompts: List[str] = []
    for n_img in num_images_per_sample:
        prompts.append(
            apply_chat_template(
                processor=processor,
                config=model_config,
                prompt=base_prompt,
                num_images=n_img,
                num_audios=0,
            )
        )
    return prompts


def main() -> None:
    """Run the batched SmolDocling demo end-to-end."""
    args = parse_args()

    # Validate input directory and prepare output directory
    ensure_dir_exists(args.images_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model and processor
    model, processor = load(MODEL_ID, trust_remote_code=True)

    # Gather images and set up batching
    all_images: List[str] = list_images_in_dir(args.images_dir)
    if len(all_images) == 0:
        raise FileNotFoundError(f"No images found in directory: {args.images_dir}")

    batch_size: int = max(1, int(args.batch_size))

    # Process in batches with progress bar (pages = images)
    processed_count = 0
    with tqdm(total=len(all_images), unit="page", desc="Processing") as pbar:
        if batch_size == 1:
            # Traditional single-sample path using non-batched generation
            for img_path in all_images:
                prompts: List[str] = build_batched_prompts(
                    base_prompt=args.prompt,
                    num_images_per_sample=[1],
                    model_config=model.config,
                    processor=processor,
                )

                try:
                    result: GenerationResult = generate(
                        model,
                        processor,
                        prompts[0],
                        image=[img_path],
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        eos_tokens=["</doctag>"],
                        verbose=False,
                    )
                except Exception:
                    # Print the full traceback for easier debugging
                    print("Generation failed with an exception:\n" + traceback.format_exc())
                    raise

                img_name = Path(img_path).stem
                out_file = out_dir / f"{img_name}.txt"
                text: str = result.text if result.text is not None else ""
                with open(out_file, "w", encoding="utf-8") as f:
                    f.write(text)

                processed_count += 1
                pbar.update(1)
        else:
            for i in range(0, len(all_images), batch_size):
                batch_images = all_images[i : i + batch_size]
                num_images_per_sample: List[int] = [1 for _ in batch_images]

                # Build prompts for this batch
                prompts: List[str] = build_batched_prompts(
                    base_prompt=args.prompt,
                    num_images_per_sample=num_images_per_sample,
                    model_config=model.config,
                    processor=processor,
                )

                # Run batched generation (greedy if temperature == 0.0)
                try:
                    results: List[GenerationResult] = generate_batched(
                        model,
                        processor,
                        prompts,
                        images=batch_images,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=1.0,
                        eos_tokens=["</doctag>"],
                        repetition_penalty=1.07,
                    )
                except Exception:
                    # Print the full traceback for easier debugging
                    print("Generation failed with an exception:\n" + traceback.format_exc())
                    raise

                # Save outputs: one .txt per image in this batch
                for img_path, res in zip(batch_images, results):
                    img_name = Path(img_path).stem
                    out_file = out_dir / f"{img_name}.txt"
                    text: str = res.text if res.text is not None else ""
                    with open(out_file, "w", encoding="utf-8") as f:
                        f.write(text)

                processed_count += len(batch_images)
                pbar.update(len(batch_images))

    # Free MLX caches at the very end
    mx.clear_cache()


if __name__ == "__main__":
    main()

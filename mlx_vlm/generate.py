import argparse
import codecs
import contextlib
import functools
import time
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.generate import maybe_quantize_kv_cache
from transformers import PreTrainedTokenizer

from .models import cache
from .prompt_utils import apply_chat_template
from .sample_utils import top_p_sampling
from .utils import (
    StoppingCriteria,
    apply_repetition_penalty,
    load,
    prepare_inputs,
    tree_reduce,
)

DEFAULT_MODEL_PATH = "mlx-community/nanoLLaVA-1.5-8bit"
DEFAULT_IMAGE = None
DEFAULT_AUDIO = None
DEFAULT_PROMPT = "What are these?"
DEFAULT_MAX_TOKENS = 256
DEFAULT_TEMPERATURE = 0.5
DEFAULT_TOP_P = 1.0
DEFAULT_SEED = 0
DEFAULT_QUANTIZED_KV_START = 5000


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate text from an image using a model."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="The path to the local model directory or Hugging Face repo.",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="The path to the adapter weights.",
    )
    parser.add_argument(
        "--image",
        type=str,
        nargs="+",
        default=DEFAULT_IMAGE,
        help="URL or path of the image to process.",
    )
    parser.add_argument(
        "--audio",
        type=str,
        nargs="+",
        default=DEFAULT_AUDIO,
        help="URL or path of the audio to process.",
    )
    parser.add_argument(
        "--resize-shape",
        type=int,
        nargs="+",
        default=None,
        help="Resize shape for the image.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Message to be processed by the model.",
    )
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="System message for the model.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Temperature for sampling.",
    )
    parser.add_argument("--chat", action="store_true", help="Chat in multi-turn style.")
    parser.add_argument("--verbose", action="store_false", help="Detailed output.")
    parser.add_argument(
        "--eos-tokens",
        type=str,
        nargs="+",
        default=None,
        help="EOS tokens to add to the tokenizer.",
    )
    parser.add_argument(
        "--max-kv-size",
        type=int,
        default=None,
        help="Maximum KV size for the prompt cache.",
    )
    parser.add_argument(
        "--kv-bits",
        type=int,
        default=None,
        help="Number of bits to quantize the KV cache to.",
    )
    parser.add_argument(
        "--kv-group-size",
        type=int,
        default=64,
        help="Group size for the KV cache.",
    )
    parser.add_argument(
        "--quantized-kv-start",
        type=int,
        default=DEFAULT_QUANTIZED_KV_START,
        help="Start index for the quantized KV cache.",
    )
    parser.add_argument(
        "--skip-special-tokens",
        action="store_true",
        help="Skip special tokens in the detokenizer.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force download the model from Hugging Face.",
    )

    return parser.parse_args()


# A stream on the default device just for generation
generation_stream = mx.new_stream(mx.default_device())


@contextlib.contextmanager
def wired_limit(model: nn.Module, streams: Optional[List[mx.Stream]] = None):
    """
    A context manager to temporarily change the wired limit.

    Note, the wired limit should not be changed during an async eval.  If an
    async eval could be running pass in the streams to synchronize with prior
    to exiting the context manager.
    """
    if not mx.metal.is_available():
        try:
            yield
        finally:
            return

    model_bytes = tree_reduce(
        lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc, model, 0
    )
    max_rec_size = mx.metal.device_info()["max_recommended_working_set_size"]
    if model_bytes > 0.9 * max_rec_size:
        model_mb = model_bytes // 2**20
        max_rec_mb = max_rec_size // 2**20
        print(
            f"[WARNING] Generating with a model that requires {model_mb} MB "
            f"which is close to the maximum recommended size of {max_rec_mb} "
            "MB. This can be slow. See the documentation for possible work-arounds: "
            "https://github.com/ml-explore/mlx-lm/tree/main#large-models"
        )
    old_limit = mx.set_wired_limit(max_rec_size)
    try:
        yield
    finally:
        if streams is not None:
            for s in streams:
                mx.synchronize(s)
        else:
            mx.synchronize()
        mx.set_wired_limit(old_limit)


@dataclass
class GenerationResult:
    text: str = ""
    token: Optional[int] = None
    logprobs: Optional[List[float]] = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    total_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    peak_memory: float = 0.0


def generate_step(
    input_ids: mx.array,
    model: nn.Module,
    pixel_values,
    mask,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    repetition_penalty: Optional[float] = None,
    repetition_context_size: Optional[int] = 20,
    top_p: float = 1.0,
    logit_bias: Optional[Dict[int, float]] = None,
    prompt_cache: Optional[List[Any]] = None,
    max_kv_size: Optional[int] = None,
    kv_bits: Optional[int] = None,
    kv_group_size: int = 64,
    quantized_kv_start: int = 0,
    **kwargs,
) -> Generator[Tuple[mx.array, mx.array], None, None]:
    """
    A generator producing token ids based on the given prompt from the model.

    Args:
        prompt (mx.array): The input prompt.
        model (nn.Module): The model to use for generation.
        temperature (float): The temperature for sampling, if 0 the argmax is used.
          Default: ``0``.
        repetition_penalty (float, optional): The penalty factor for repeating
          tokens.
        repetition_context_size (int, optional): The number of tokens to
          consider for repetition penalty. Default: ``20``.
        top_p (float, optional): Nulceus sampling, higher means model considers
          more less likely words.
        logit_bias (dictionary, optional): Additive logit bias.

    Yields:
        Generator[Tuple[mx.array, mx.array], None, None]: A generator producing
          one token and a vector of log probabilities.
    """

    quantize_cache_fn = functools.partial(
        maybe_quantize_kv_cache,
        quantized_kv_start=quantized_kv_start,
        kv_group_size=kv_group_size,
        kv_bits=kv_bits,
    )

    def sample(logits: mx.array) -> Tuple[mx.array, float]:
        if logit_bias:
            indices = mx.array(list(logit_bias.keys()))
            values = mx.array(list(logit_bias.values()))
            logits[:, indices] += values
        logprobs = logits - mx.logsumexp(logits)

        if temperature == 0:
            token = mx.argmax(logits, axis=-1)
        else:
            if top_p > 0 and top_p < 1.0:
                token = top_p_sampling(logits, top_p, temperature)
            else:
                token = mx.random.categorical(logits * (1 / temperature))

        return token, logprobs

    if repetition_penalty and (
        repetition_penalty < 0 or not isinstance(repetition_penalty, float)
    ):
        raise ValueError(
            f"repetition_penalty must be a non-negative float, got {repetition_penalty}"
        )

    y = input_ids
    # Create the KV cache for generation
    if prompt_cache is None:
        prompt_cache = cache.make_prompt_cache(
            model.language_model,
            max_kv_size=max_kv_size,
        )

    repetition_context = input_ids.reshape(-1).tolist()

    if repetition_context_size:
        repetition_context = repetition_context[-repetition_context_size:]

    def _step(y, **kwargs):
        with mx.stream(generation_stream):
            nonlocal repetition_context
            if "decoder_input_ids" in kwargs:
                outputs = model.language_model(
                    cache=prompt_cache,
                    **kwargs,
                )
            else:
                outputs = model.language_model(
                    y[None],
                    cache=prompt_cache,
                    **kwargs,
                )

            logits = outputs.logits[:, -1, :]

            if repetition_penalty:
                logits = apply_repetition_penalty(
                    logits, repetition_context, repetition_penalty
                )
                y, logprobs = sample(logits)
                repetition_context.append(y.item())
            else:
                y, logprobs = sample(logits)

            if repetition_context_size:
                if len(repetition_context) > repetition_context_size:
                    repetition_context = repetition_context[-repetition_context_size:]

            quantize_cache_fn(prompt_cache)
            return y, logprobs.squeeze(0)

    outputs = model(input_ids, pixel_values, cache=prompt_cache, mask=mask, **kwargs)

    logits = outputs.logits[:, -1, :]
    quantize_cache_fn(prompt_cache)
    y, logprobs = sample(logits)
    mx.async_eval(y)

    if outputs.cross_attention_states is not None:
        kwargs = {
            k: v
            for k, v in zip(
                ["cross_attention_states"], [outputs.cross_attention_states]
            )
        }
    elif outputs.encoder_outputs is not None:
        kwargs = {
            "decoder_input_ids": y[None],
            "encoder_outputs": outputs.encoder_outputs,
        }
    else:
        kwargs = {}

    n = 0
    while True:
        if n != max_tokens:
            next_y, next_logprobs = _step(y, **kwargs)
            mx.async_eval(next_y)
            if "decoder_input_ids" in kwargs:
                kwargs["decoder_input_ids"] = next_y[None]
            yield y.item(), logprobs
            y, logprobs = next_y, next_logprobs
        if n == max_tokens:
            break

        n += 1

        # Periodically clear cache to prevent memory accumulation
        if n % 256 == 0:  # Clear cache every 256 tokens
            mx.clear_cache()


def stream_generate(
    model: nn.Module,
    processor: PreTrainedTokenizer,
    prompt: str,
    image: Union[str, List[str]] = None,
    audio: Union[str, List[str]] = None,
    **kwargs,
) -> Union[str, Generator[str, None, None]]:
    """
    A generator producing text based on the given prompt from the model.

    Args:
        prompt (mx.array): The input prompt.
        model (nn.Module): The model to use for generation.
        max_tokens (int): The ma
        kwargs: The remaining options get passed to :func:`generate_step`.
          See :func:`generate_step` for more details.

    Yields:
        Generator[Tuple[mx.array, mx.array]]: A generator producing text.
    """
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    # Skip special tokens
    skip_special_tokens = kwargs.pop("skip_special_tokens", False)
    skip_special_token_ids = (
        set(tokenizer.all_special_ids)
        if skip_special_tokens and hasattr(tokenizer, "all_special_ids")
        else []
    )

    add_special_tokens = (
        not hasattr(processor, "chat_template")
        if model.config.model_type in ["gemma3", "gemma3n"]
        else True
    )

    resize_shape = kwargs.pop("resize_shape", None)
    image_token_index = getattr(model.config, "image_token_index", None)

    if kwargs.get("input_ids", None) is not None:
        input_ids = kwargs.pop("input_ids")
        pixel_values = kwargs.pop("pixel_values", None)
        mask = kwargs.pop("mask", None)
    else:
        inputs = prepare_inputs(
            processor,
            images=image,
            audio=audio,
            prompts=prompt,
            image_token_index=image_token_index,
            resize_shape=resize_shape,
            add_special_tokens=add_special_tokens,
        )
        input_ids = inputs.get("input_ids", None)
        pixel_values = inputs.get("pixel_values", None)
        mask = inputs.get("attention_mask", None)
        data_kwargs = {
            k: v
            for k, v in inputs.items()
            if k not in ["input_ids", "pixel_values", "attention_mask"]
        }
        kwargs.update(data_kwargs)

    with wired_limit(model, [generation_stream]):
        detokenizer = processor.detokenizer
        detokenizer.reset()
        tic = time.perf_counter()
        for n, (token, logprobs) in enumerate(
            generate_step(input_ids, model, pixel_values, mask, **kwargs)
        ):
            if n == 0:
                prompt_time = time.perf_counter() - tic
                prompt_tps = input_ids.size / prompt_time
                tic = time.perf_counter()

            # Stop generation if the token is in the eos_token_ids
            if tokenizer.stopping_criteria(token):
                break

            detokenizer.add_token(token, skip_special_token_ids=skip_special_token_ids)

            # Yield the last segment if streaming
            yield GenerationResult(
                text=detokenizer.last_segment,
                token=token,
                logprobs=logprobs,
                prompt_tokens=input_ids.size,
                generation_tokens=n + 1,
                total_tokens=input_ids.size + n + 1,
                prompt_tps=prompt_tps,
                generation_tps=(n + 1) / (time.perf_counter() - tic),
                peak_memory=mx.get_peak_memory() / 1e9,
            )

        detokenizer.finalize()
        yield GenerationResult(
            text=detokenizer.last_segment,
            token=token,
            logprobs=logprobs,
            prompt_tokens=input_ids.size,
            generation_tokens=n + 1,
            total_tokens=input_ids.size + n + 1,
            prompt_tps=prompt_tps,
            generation_tps=(n + 1) / (time.perf_counter() - tic),
            peak_memory=mx.get_peak_memory() / 1e9,
        )

        # Cleanup after generation
        mx.clear_cache()


def _apply_repetition_penalty_batched(
    logits: mx.array, contexts: list[list[int]], penalty: float
) -> mx.array:
    """Apply repetition penalty per sample in a batch.

    :param logits: Logits of shape ``(B, V)``.
    :param contexts: Previously generated token ids per batch item.
    :param penalty: Repetition penalty factor.
    :returns: Logits with in-place penalty applied.
    """
    B = logits.shape[0]
    for b in range(B):
        if len(contexts[b]) > 0:
            logits_b = logits[b : b + 1]
            logits_b = apply_repetition_penalty(logits_b, contexts[b], penalty)
            logits[b : b + 1] = logits_b
    return logits


def generate_step_batched(
    input_ids: mx.array,
    model: nn.Module,
    pixel_values: mx.array | None,
    mask: mx.array | None,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    repetition_penalty: float | None = None,
    repetition_context_size: int | None = 20,
    top_p: float = 1.0,
    logit_bias: dict[int, float] | None = None,
    prompt_cache: list[Any] | None = None,
    max_kv_size: int | None = None,
    kv_bits: int | None = None,
    kv_group_size: int = 64,
    quantized_kv_start: int = 0,
    **kwargs,
) -> Generator[Tuple[mx.array, mx.array], None, None]:
    """Batched greedy/token-sampling generation step with KV-cache.

    :param input_ids: Input token ids, shape ``(B, T)``.
    :param model: Model implementing a language_model with KV-cache.
    :param pixel_values: Multimodal pixel inputs, supports ``(B, N, C, H, W)`` or
        ``(N, C, H, W)`` for single-sample; pass ``None`` for text-only.
    :param mask: Optional attention mask; used only to find last valid token per sample.
    :param max_tokens: Maximum new tokens to generate.
    :param temperature: Temperature; ``0.0`` uses greedy argmax.
    :param repetition_penalty: Optional repetition penalty factor.
    :param repetition_context_size: Context window length for repetition penalty.
    :param top_p: Top-p nucleus sampling parameter when ``temperature > 0``.
    :param logit_bias: Optional additive logit bias mapping token id to bias.
    :param prompt_cache: Pre-allocated KV-cache; created if ``None``.
    :param max_kv_size: Optional max KV size for rotating cache.
    :param kv_bits: Optional KV quantization bit-width.
    :param kv_group_size: KV quantization group size.
    :param quantized_kv_start: Token index to start quantizing KV.
    :returns: Yields tuples of ``(tokens, logprobs)`` where tokens is ``(B,)`` and
        logprobs is ``(B, V)`` for each generated step.
    """

    quantize_cache_fn = functools.partial(
        maybe_quantize_kv_cache,
        quantized_kv_start=quantized_kv_start,
        kv_group_size=kv_group_size,
        kv_bits=kv_bits,
    )

    def sample(logits: mx.array) -> Tuple[mx.array, mx.array]:
        # logits: (B, V)
        if logit_bias is not None and len(logit_bias) > 0:
            indices = mx.array(list(logit_bias.keys()))
            values = mx.array(list(logit_bias.values()))
            # Broadcast add across batch
            logits[:, indices] += values

        # logprobs per-sample
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        if temperature == 0.0:
            token = mx.argmax(logits, axis=-1)
        else:
            if top_p > 0.0 and top_p < 1.0:
                token = top_p_sampling(logits, top_p, temperature)
            else:
                token = mx.random.categorical(logits * (1.0 / temperature))

        return token, logprobs

    if repetition_penalty is not None and (
        (repetition_penalty < 0.0) or (not isinstance(repetition_penalty, float))
    ):
        raise ValueError(
            f"repetition_penalty must be a non-negative float, got {repetition_penalty}"
        )

    # Prepare caches and repetition context per sample
    B = int(input_ids.shape[0])
    T = int(input_ids.shape[1])

    if prompt_cache is None:
        prompt_cache = cache.make_prompt_cache(
            model.language_model, max_kv_size=max_kv_size
        )

    # Initialize per-sample repetition contexts
    repetition_contexts: list[list[int]] = []
    input_ids_np = input_ids.reshape(-1).tolist()
    # Split flattened tokens into B chunks of length T
    for b in range(B):
        start = b * T
        end = start + T
        ctx = input_ids_np[start:end]
        if repetition_context_size is not None and repetition_context_size > 0:
            ctx = ctx[-repetition_context_size:]
        repetition_contexts.append(ctx)

    def _step(y_tokens: mx.array, **kw) -> Tuple[mx.array, mx.array]:
        # y_tokens: (B,) -> (B, 1)
        with mx.stream(generation_stream):
            # Decoder-only path
            outputs = model.language_model(y_tokens[:, None], cache=prompt_cache, **kw)
            next_logits = outputs.logits[:, -1, :]

            if repetition_penalty is not None:
                next_logits = _apply_repetition_penalty_batched(
                    next_logits, repetition_contexts, repetition_penalty
                )

            next_y, next_logprobs = sample(next_logits)

            # Update contexts
            if repetition_penalty is not None:
                for b in range(B):
                    repetition_contexts[b].append(int(next_y[b].item()))
                    if (
                        repetition_context_size is not None
                        and len(repetition_contexts[b]) > repetition_context_size
                    ):
                        repetition_contexts[b] = repetition_contexts[b][
                            -repetition_context_size:
                        ]

            quantize_cache_fn(prompt_cache)
            return next_y, next_logprobs

    # Run prompt once to fill caches
    outputs = model(input_ids, pixel_values, cache=prompt_cache, mask=mask, **kwargs)
    # Select logits at the last non-pad token per sample
    logits_all = outputs.logits  # (B, T, V)

    if mask is not None:
        # mask is (B, T) with 1 for valid tokens
        mask_np = np.array(mask)
        last_indices = [int(np.maximum(mask_np[b].sum() - 1, 0)) for b in range(B)]
    else:
        last_indices = [T - 1 for _ in range(B)]

    # Gather per-sample last logits
    gather_logits = []
    for b in range(B):
        gather_logits.append(logits_all[b : b + 1, last_indices[b] : last_indices[b] + 1, :])
    logits = mx.concatenate(gather_logits, axis=0).squeeze(axis=1)  # (B, V)

    quantize_cache_fn(prompt_cache)
    y, logprobs = sample(logits)
    mx.async_eval(y)

    n = 0
    while True:
        if n != max_tokens:
            next_y, next_logprobs = _step(y, **kwargs)
            mx.async_eval(next_y)
            yield y, logprobs
            y, logprobs = next_y, next_logprobs
            n += 1

            # Periodically clear cache to prevent memory accumulation
            if (n % 256) == 0:
                mx.clear_cache()
        else:
            return


def generate_batched(
    model: nn.Module,
    processor: PreTrainedTokenizer,
    prompts: list[str],
    images: list[list[str]] | None = None,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    eos_tokens: list[str] | None = None,
    resize_shape: tuple[int, int] | None = None,
    add_special_tokens: bool = False,
    prompt_cache: list[Any] | None = None,
    max_kv_size: int | None = None,
    kv_bits: int | None = None,
    kv_group_size: int = 64,
    quantized_kv_start: int = DEFAULT_QUANTIZED_KV_START,
    repetition_penalty: float | None = None,
    repetition_context_size: int | None = 20,
    logit_bias: dict[int, float] | None = None,
    **kwargs,
) -> list[GenerationResult]:
    """Generate greedily (or sampled) for a batch of text+image inputs.

    :param model: The model.
    :param processor: Tokenizer/processor instance.
    :param prompts: List of prompts (already templated if needed).
    :param images: List of per-sample image path lists; pass ``None`` for text-only.
    :param max_tokens: Maximum number of new tokens per sample.
    :param temperature: Temperature; ``0.0`` uses greedy argmax.
    :param top_p: Top-p nucleus sampling parameter when ``temperature > 0``.
    :param eos_tokens: Optional additional EOS string tokens.
    :param resize_shape: Optional image resize shape ``(W, H)``.
    :param add_special_tokens: Whether to add special tokens at processing time.
    :param prompt_cache: Pre-allocated KV-cache; created if ``None``.
    :param max_kv_size: Optional max KV size for rotating cache.
    :param kv_bits: Optional KV quantization bit-width.
    :param kv_group_size: KV quantization group size.
    :param quantized_kv_start: Token index to start quantizing KV.
    :param repetition_penalty: Optional repetition penalty.
    :param repetition_context_size: Context length for repetition penalty.
    :param logit_bias: Optional additive logit bias.
    :returns: List of GenerationResult (one per sample) with final text and stats.
    """
    if images is not None:
        if len(images) != len(prompts):
            raise ValueError(
                f"images length ({len(images)}) must match prompts length ({len(prompts)})."
            )

    # Resolve tokenizer and stopping criteria
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    if eos_tokens is not None:
        tokenizer.stopping_criteria.add_eos_token_ids(eos_tokens)
    else:
        tokenizer.stopping_criteria.reset(model.config.eos_token_id)

    # Prepare model inputs in batch or accept provided tensors
    if kwargs.get("input_ids", None) is not None:
        input_ids = kwargs.pop("input_ids")
        pixel_values = kwargs.pop("pixel_values", None)
        mask = kwargs.pop("mask", None)
    else:
        image_token_index = getattr(model.config, "image_token_index", None)
        inputs = prepare_inputs(
            processor,
            images=images,
            audio=None,
            prompts=prompts,
            image_token_index=image_token_index,
            resize_shape=resize_shape,
            add_special_tokens=add_special_tokens,
        )
        input_ids = inputs.get("input_ids", None)
        pixel_values = inputs.get("pixel_values", None)
        mask = inputs.get("attention_mask", None)

    # Ensure pixel_values have shape (B, N, C, H, W)
    if pixel_values is not None:
        if len(pixel_values.shape) == 4 and int(pixel_values.shape[0]) == int(input_ids.shape[0]):
            # (B, C, H, W) -> (B, 1, C, H, W)
            pixel_values = mx.expand_dims(pixel_values, axis=1)
        elif len(pixel_values.shape) == 4 and int(pixel_values.shape[0]) != int(input_ids.shape[0]):
            # Assume current shape is (N, C, H, W) for single-sample; make it (1, N, C, H, W)
            pixel_values = mx.expand_dims(pixel_values, axis=0)

    # Allocate text collectors per sample
    B = int(input_ids.shape[0])
    token_lists: list[list[int]] = [[] for _ in range(B)]

    with wired_limit(model, [generation_stream]):
        tic = time.perf_counter()
        last_logprobs = None
        step_iter = generate_step_batched(
            input_ids,
            model,
            pixel_values,
            mask,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            logit_bias=logit_bias,
            prompt_cache=prompt_cache,
            max_kv_size=max_kv_size,
            kv_bits=kv_bits,
            kv_group_size=kv_group_size,
            quantized_kv_start=quantized_kv_start,
            repetition_penalty=repetition_penalty,
            repetition_context_size=repetition_context_size,
        )

        # Per-sample stopping
        finished = [False for _ in range(B)]
        total_steps = 0
        for tokens, logprobs in step_iter:
            total_steps += 1
            last_logprobs = logprobs

            # tokens: (B,)
            t_np = np.array(tokens)
            for b in range(B):
                if not finished[b]:
                    tok = int(t_np[b])
                    if tokenizer.stopping_criteria(tok):
                        finished[b] = True
                    else:
                        token_lists[b].append(tok)

            if all(finished):
                break

        # Decode texts
        results: list[GenerationResult] = []
        elapsed = time.perf_counter() - tic
        for b in range(B):
            text_b = tokenizer.decode(token_lists[b]) if len(token_lists[b]) > 0 else ""
            prompt_tokens_b = int(input_ids.shape[1])
            gen_tokens_b = len(token_lists[b])
            results.append(
                GenerationResult(
                    text=text_b,
                    token=token_lists[b][-1] if gen_tokens_b > 0 else None,
                    logprobs=last_logprobs[b].tolist() if last_logprobs is not None else None,
                    prompt_tokens=prompt_tokens_b,
                    generation_tokens=gen_tokens_b,
                    total_tokens=prompt_tokens_b + gen_tokens_b,
                    prompt_tps=float("nan"),
                    generation_tps=(gen_tokens_b / elapsed) if elapsed > 0.0 else 0.0,
                    peak_memory=mx.get_peak_memory() / 1e9,
                )
            )

        mx.clear_cache()
        return results

def generate(
    model: nn.Module,
    processor: PreTrainedTokenizer,
    prompt: str,
    image: Union[str, List[str]] = None,
    audio: Union[str, List[str]] = None,
    verbose: bool = False,
    **kwargs,
) -> GenerationResult:
    """
    Generate text from the model.

    Args:
       model (nn.Module): The language model.
       tokenizer (PreTrainedTokenizer): The tokenizer.
       prompt (str): The string prompt.
       temperature (float): The temperature for sampling (default 0).
       max_tokens (int): The maximum number of tokens (default 100).
       verbose (bool): If ``True``, print tokens and timing information
           (default ``False``).
       formatter (Optional[Callable]): A function which takes a token and a
           probability and displays it.
       repetition_penalty (float, optional): The penalty factor for repeating tokens.
       repetition_context_size (int, optional): The number of tokens to consider for repetition penalty.
    """

    if verbose:
        print("=" * 10)
        files = []
        if image is not None:
            files.extend(image)
        if audio is not None:
            files.extend(audio)
        if kwargs.get("video") is not None:
            files.extend(kwargs.get("video"))

        print(f"Files: {files}", "\n")

        print("Prompt:", prompt)

    text = ""
    last_response = None

    eos_tokens = kwargs.get("eos_tokens", None)
    stopping_criteria = kwargs.get("stopping_criteria", None)

    # Get the tokenizer
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    # Add custom EOS tokens to the stopping criteria
    if eos_tokens is not None:
        tokenizer.stopping_criteria.add_eos_token_ids(eos_tokens)

    # Use custom stopping criteria
    elif stopping_criteria is not None:
        if isinstance(stopping_criteria, StoppingCriteria) or callable(
            stopping_criteria
        ):
            tokenizer.stopping_criteria = stopping_criteria
        else:
            raise ValueError(
                "stopping_criteria must be an instance of StoppingCriteria or a callable"
            )
    else:
        tokenizer.stopping_criteria.reset(model.config.eos_token_id)

    for response in stream_generate(model, processor, prompt, image, audio, **kwargs):
        if verbose:
            print(response.text, end="", flush=True)
        text += response.text
        last_response = response

    if verbose:
        print("\n" + "=" * 10)
        if len(text) == 0:
            print("No text generated for this prompt")
            return GenerationResult(
                text=text,
                token=None,
                logprobs=None,
                prompt_tokens=0,
                generation_tokens=0,
                total_tokens=0,
                prompt_tps=0.0,
                generation_tps=0.0,
                peak_memory=mx.get_peak_memory() / 1e9,
            )
        print(
            f"Prompt: {last_response.prompt_tokens} tokens, "
            f"{last_response.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"Generation: {last_response.generation_tokens} tokens, "
            f"{last_response.generation_tps:.3f} tokens-per-sec"
        )
        print(f"Peak memory: {last_response.peak_memory:.3f} GB")

    return GenerationResult(
        text=text,
        token=last_response.token,
        logprobs=last_response.logprobs,
        prompt_tokens=last_response.prompt_tokens,
        generation_tokens=last_response.generation_tokens,
        total_tokens=last_response.total_tokens,
        prompt_tps=last_response.prompt_tps,
        generation_tps=last_response.generation_tps,
        peak_memory=last_response.peak_memory,
    )


def main():
    args = parse_arguments()
    if isinstance(args.image, str):
        args.image = [args.image]

    model, processor = load(args.model, args.adapter_path, trust_remote_code=True)
    config = model.config

    prompt = args.prompt

    num_images = len(args.image) if args.image is not None else 0
    num_audios = (
        1 if args.audio is not None else 0
    )  # TODO: Support multiple audio files
    prompt = apply_chat_template(
        processor, config, prompt, num_images=num_images, num_audios=num_audios
    )

    kwargs = {}

    if args.resize_shape is not None:
        if len(args.resize_shape) not in [1, 2]:
            raise ValueError("Resize shape must be 1 or 2 integers")
        kwargs["resize_shape"] = (
            (args.resize_shape[0],) * 2
            if len(args.resize_shape) == 1
            else tuple(args.resize_shape)
        )

    if args.eos_tokens is not None:
        eos_tokens = []
        for token in args.eos_tokens:
            try:
                decoded_token = codecs.decode(token, "unicode_escape")
                eos_tokens.append(decoded_token)
            except (UnicodeDecodeError, UnicodeError):
                eos_tokens.append(token)
        kwargs["eos_tokens"] = eos_tokens

    if args.skip_special_tokens:
        kwargs["skip_special_tokens"] = args.skip_special_tokens

    if args.chat:
        chat = []
        if args.system:
            chat.append({"role": "system", "content": args.system})
        while user := input("User:"):
            chat.append({"role": "user", "content": user})
            prompt = apply_chat_template(
                processor, config, chat, num_images=len(args.image)
            )
            response = ""
            print("Assistant:", end="")
            for chunk in stream_generate(
                model,
                processor,
                prompt,
                args.image,
                args.audio,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                **kwargs,
            ):
                response += chunk.text
                print(chunk.text, end="")

            chat.append({"role": "assistant", "content": response})
            print()

    else:
        result = generate(
            model,
            processor,
            prompt,
            image=args.image,
            audio=args.audio,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            verbose=args.verbose,
            prompt_cache=None,  # TODO: Load prompt cache from file
            max_kv_size=args.max_kv_size,
            kv_bits=args.kv_bits,
            kv_group_size=args.kv_group_size,
            quantized_kv_start=args.quantized_kv_start,
            **kwargs,
        )
        if not args.verbose:
            print(result.text)


if __name__ == "__main__":
    print(
        "Calling `python -m mlx_vlm.generate ...` directly is deprecated."
        " Use `mlx_vlm generate` or `python -m mlx_vlm generate` instead."
    )
    main()

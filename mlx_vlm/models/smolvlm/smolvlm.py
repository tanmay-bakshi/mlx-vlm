import mlx.core as mx
import numpy as np

from ..idefics3 import LanguageModel
from ..idefics3 import Model as Idefics3Model
from ..idefics3 import VisionModel
from .config import ModelConfig, TextConfig, VisionConfig


class Model(Idefics3Model):
    def _prepare_inputs_for_multimodal(
        self, image_features: mx.array, inputs_embeds: mx.array, input_ids: mx.array
    ) -> mx.array:
        """Merge text and image features for a single-sample batch.

        :param image_features: Image features of shape ``(N, S, D_img)``.
        :param inputs_embeds: Text embeddings of shape ``(1, T, D_text)``.
        :param input_ids: Token ids of shape ``(1, T)``.
        :returns: Final input embeddings of shape ``(1, T, D_text)``.
        """
        # Assumes bs == 1

        B, T, _ = inputs_embeds.shape
        N, S, _ = image_features.shape

        image_offset = 0
        cur_embeds = inputs_embeds[0]

        # Find positions of <image> tokens in the text
        image_token_index = self.config.image_token_index
        image_positions = np.where(input_ids == image_token_index)[1].tolist()
        num_image_tokens = len(image_positions)

        # If no <image> => text-only
        if num_image_tokens == 0:
            empty_slice = image_features[0][:0, :]  # shape (0, D)
            return mx.concatenate([cur_embeds, empty_slice], axis=0)

        # Typically, if each image is S embeddings, we expect the total # of <image> tokens
        # in this sample to be multiple of S => each group of S tokens = 1 image
        if (num_image_tokens % S) != 0:
            raise ValueError(
                f"Input has {num_image_tokens} <image> tokens, not a multiple of S={S}. "
                "Cannot map them to blocks of shape (S, D)."
            )

        chunks = [image_positions[i : i + S] for i in range(0, num_image_tokens, S)]

        segments = []
        text_start = 0

        # For each chunk (each chunk => 1 image)
        for chunk in chunks:
            cur_block = image_features[image_offset]
            image_offset += 1

            # We'll iterate over the S positions in ascending order
            for i_s, pos in enumerate(chunk):
                if pos > text_start:
                    segments.append(cur_embeds[text_start:pos])
                # Then add one row from cur_block => shape (1, D)
                row_of_block = cur_block[i_s : i_s + 1, :]
                segments.append(row_of_block)
                text_start = pos + 1

        # leftover text after the final <image> token
        if text_start < T:
            segments.append(cur_embeds[text_start:])

        # cat them into a single (T_b, D) tensor
        merged_sample = mx.concatenate(segments, axis=0)
        return mx.expand_dims(merged_sample, axis=0)

    def get_input_embeddings(
        self,
        input_ids: mx.array | None = None,
        pixel_values: mx.array | None = None,
        pixel_attention_mask: mx.array | None = None,
    ) -> mx.array:
        """Return text+image merged embeddings supporting batched inputs.

        Handles pixel inputs shaped as ``(N, C, H, W)`` for single-sample, or
        ``(B, N, C, H, W)`` for batched samples. Image features are computed in
        a single batch across all images for efficiency, then merged back into
        each sample at the positions of the ``image_token_index``.

        :param input_ids: Token ids of shape ``(B, T)``.
        :param pixel_values: Pixel arrays shaped ``(N, C, H, W)`` or
            ``(B, N, C, H, W)``. If ``None`` returns text embeddings only.
        :param pixel_attention_mask: Unused for this model.
        :returns: Final input embeddings of shape ``(B, T, D_text)``.
        """
        if pixel_values is None:
            return self.language_model.embed_tokens(input_ids)

        # Text embeddings (B, T, D_text)
        inputs_embeds = self.language_model.embed_tokens(input_ids)

        # Normalize pixel_values shape to (B, N, C, H, W)
        if len(pixel_values.shape) == 4:
            # Single-sample path: (N, C, H, W) -> (1, N, C, H, W)
            pixel_values = mx.expand_dims(pixel_values, axis=0)

        if len(pixel_values.shape) != 5:
            raise ValueError(
                f"Expected pixel_values with 4 or 5 dims, got shape {pixel_values.shape}"
            )

        B, N_max, C, H, W = pixel_values.shape

        # Count images per sample from text by using <image> token occurrences
        # Each image contributes S tokens; we will derive S after vision forward
        image_token_index = self.config.image_token_index
        input_ids_np = np.array(input_ids)
        image_token_counts = [int((input_ids_np[b] == image_token_index).sum()) for b in range(B)]

        # Flatten valid images across the batch in sample-major order
        # We conservatively send all N_max images through the vision model,
        # then later ignore unused ones based on token counts. This avoids
        # Python-side slicing that could lead to shape mismatches across devices.
        flat_pixels = pixel_values.reshape(B * N_max, C, H, W)

        # Vision forward in batch (BN, H, W, C)
        pooler_output, _, _ = self.vision_model(
            flat_pixels.transpose(0, 2, 3, 1), output_hidden_states=True
        )
        # Project to text space and reshape back to (B, N_max, S, D_text)
        image_features = self.connector(pooler_output)  # (BN, S, D_text)
        BN, S, D_text = image_features.shape
        image_features = image_features.reshape(B, N_max, S, D_text)

        # Merge per-sample
        merged_embeds: list[mx.array] = []
        for b in range(B):
            cur_input_ids = input_ids[b : b + 1]
            cur_embeds = inputs_embeds[b : b + 1]

            # Collect positions of image tokens for this sample
            image_positions = np.where(np.array(cur_input_ids) == image_token_index)[1].tolist()
            num_image_tokens = len(image_positions)

            if num_image_tokens == 0:
                merged_embeds.append(cur_embeds)
                continue

            if (num_image_tokens % S) != 0:
                raise ValueError(
                    f"Sample {b} has {num_image_tokens} <image> tokens, not a multiple of S={S}."
                )

            # Number of images for this sample (may be < N_max due to padding)
            num_images_b = num_image_tokens // S
            # Slice only the valid images for this sample
            cur_image_feats = image_features[b, :num_images_b]  # (num_images_b, S, D_text)

            merged = self._prepare_inputs_for_multimodal(
                cur_image_feats, cur_embeds, cur_input_ids
            )  # (1, T, D_text)
            merged_embeds.append(merged)

        return mx.concatenate(merged_embeds, axis=0)

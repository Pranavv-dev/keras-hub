"""Convert Moondream Hugging Face checkpoints to KerasHub preset format.

The converted model is compared with the reference implementation before the
preset is saved. The comparison runs in `float32` and needs about 8 GB of
memory.

Usage:
    python tools/checkpoint_conversion/convert_moondream_checkpoints.py \
        --preset moondream2
"""

import gc
import os
import sys
import urllib.request

os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import torch
from absl import app
from absl import flags
from PIL import Image
from transformers import AutoModelForCausalLM

import keras_hub

PRESET_MAP = {"moondream2": "vikhyatk/moondream2"}

IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
# The reference implementation ends questions with two answer tokens.
PROMPTS = (
    "<|md_reserved_0|>describe<|md_reserved_1|>normal<|md_reserved_2|>",
    "<|md_reserved_0|>query<|md_reserved_1|>How many cats are there?"
    "<|md_reserved_2|><|md_reserved_2|>",
)
NEW_TOKENS = 32
# The logits reach about 30, and differ by up to 2e-4 on a T4 GPU.
LOGITS_ATOL = 1e-2

FLAGS = flags.FLAGS
flags.DEFINE_enum(
    "preset", None, list(PRESET_MAP), "The KerasHub preset to convert."
)


def load_image():
    with urllib.request.urlopen(IMAGE_URL, timeout=60) as response:
        return Image.open(response).convert("RGB")


def compute_reference_outputs(hf_preset, image, device):
    """Greedy decode every prompt with the reference implementation."""
    model = AutoModelForCausalLM.from_pretrained(
        hf_preset, trust_remote_code=True
    )
    model = model.to(device).float().eval().model
    # The reference functions live in modules next to the model class.
    package = type(model).__module__.rsplit(".", 1)[0]
    crop_module = sys.modules[f"{package}.image_crops"]
    text_module = sys.modules[f"{package}.text"]
    vision_module = sys.modules[f"{package}.vision"]
    # On macOS the reference moves this op to the GPU.
    vision_module.adaptive_avg_pool2d = torch.nn.functional.adaptive_avg_pool2d
    config = model.config

    # This is `prepare_crops()`, without rounding the pixels to `bfloat16`.
    crops = crop_module.overlap_crop_image(
        np.array(image),
        max_crops=config.vision.max_crops,
        overlap_margin=config.vision.overlap_margin,
    )
    pixels = torch.from_numpy(crops["crops"].transpose(0, 3, 1, 2).copy())
    pixels = pixels.to(device).float() / 127.5 - 1.0
    features = vision_module.vision_encoder(pixels, model.vision, config.vision)
    grid_size = config.vision.crop_size // config.vision.enc_patch_size
    local_features = crop_module.reconstruct_from_crops(
        features[1:].view(-1, grid_size, grid_size, config.vision.enc_dim),
        crops["tiling"],
        overlap_margin=config.vision.overlap_margin,
        patch_size=1,
    )
    image_embeddings = vision_module.vision_projection(
        features[0], local_features, model.vision, config.vision
    )

    outputs = []
    for prompt in PROMPTS:
        prompt_ids = model.tokenizer.encode(prompt).ids
        new_ids = []
        first_logits = None
        while len(new_ids) < NEW_TOKENS:
            token_ids = [config.tokenizer.bos_id] + prompt_ids + new_ids
            with torch.device(device):
                x = text_module.text_encoder(
                    torch.tensor(token_ids), model.text
                )
                x = torch.cat((x[:1], image_embeddings, x[1:]))[None]
                x = text_module._produce_hidden(x, model.text, config.text)
                logits = text_module.lm_head(x, model.text)[0]
            if first_logits is None:
                first_logits = logits.cpu().numpy()
            else:
                logits[config.tokenizer.answer_id] = -float("inf")
            next_id = int(logits.argmax())
            if next_id == config.tokenizer.eos_id:
                break
            new_ids.append(next_id)
        outputs.append(
            {
                "prompt_ids": prompt_ids,
                "logits": first_logits,
                "new_ids": new_ids,
                "text": model.tokenizer.decode(new_ids),
            }
        )
    return outputs


def validate(model, image, reference_outputs):
    tokenizer = model.preprocessor.tokenizer
    prefix_length = 1 + model.backbone.image_sequence_length
    for prompt, expected in zip(PROMPTS, reference_outputs):
        length = prefix_length + len(expected["prompt_ids"])
        inputs = model.preprocessor.generate_preprocess(
            {"images": np.asarray(image)[None], "prompts": [prompt]},
            sequence_length=length + NEW_TOKENS,
        )
        inputs = {
            key: keras.ops.convert_to_tensor(value)
            for key, value in inputs.items()
        }
        token_ids = keras.ops.convert_to_numpy(inputs["token_ids"])[0]
        np.testing.assert_array_equal(
            token_ids[prefix_length:length], expected["prompt_ids"]
        )

        hidden_states = model.backbone(inputs)[:, length - 1]
        logits = model.backbone.token_embedding(hidden_states, reverse=True)
        logits = keras.ops.convert_to_numpy(logits)[0]
        error = np.max(np.abs(logits - expected["logits"]))
        print(f"Max logits difference: {error:.2e}")
        np.testing.assert_allclose(
            logits, expected["logits"], rtol=0, atol=LOGITS_ATOL
        )

        outputs = model.generate_step(
            inputs, stop_token_ids=[tokenizer.end_token_id]
        )
        new_ids = keras.ops.convert_to_numpy(outputs["token_ids"])[0, length:]
        new_ids = new_ids.tolist()
        if tokenizer.end_token_id in new_ids:
            new_ids = new_ids[: new_ids.index(tokenizer.end_token_id)]
        print("Reference:", expected["text"])
        print("KerasHub: ", tokenizer.detokenize(new_ids))
        if new_ids != expected["new_ids"]:
            raise ValueError("The generated tokens do not match.")


def main(_):
    preset = FLAGS.preset
    hf_preset = PRESET_MAP[preset]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = load_image()

    with torch.no_grad():
        reference_outputs = compute_reference_outputs(hf_preset, image, device)
        # Free the reference before loading the second model.
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        model = keras_hub.models.MoondreamCausalLM.from_preset(
            f"hf://{hf_preset}", dtype="float32"
        )
        validate(model, image, reference_outputs)
        print("The outputs match.")

    del model
    gc.collect()
    # Save in the dtype of the original checkpoint.
    model = keras_hub.models.MoondreamCausalLM.from_preset(
        f"hf://{hf_preset}", dtype="bfloat16"
    )
    model.save_to_preset(f"./{preset}")
    print(f"Saved the preset to ./{preset}")


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)

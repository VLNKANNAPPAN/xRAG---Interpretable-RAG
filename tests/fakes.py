"""Deterministic token offsets, not a real language tokenizer."""

import re


class Tokenizer:
    model_max_length = 128

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(
        self, text, add_special_tokens=True, return_offsets_mapping=False, **kwargs
    ):
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        result = {
            "input_ids": list(range(len(offsets) + (2 if add_special_tokens else 0)))
        }
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

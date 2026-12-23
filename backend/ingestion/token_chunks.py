"""Token-bounded, character-bounded exact slices of retained extracted page text."""

import hashlib
import re

MAX_PASSAGE_CHARACTERS = 4000


def token_chunks(segments, tokenizer, sequence_limit, fingerprint, overlap=24):
    limit = min(sequence_limit, getattr(tokenizer, "model_max_length", sequence_limit))
    budget = limit - tokenizer.num_special_tokens_to_add(pair=False)
    if budget < 2 or overlap < 0:
        raise ValueError(
            "Require a usable tokenizer sequence limit and nonnegative overlap"
        )
    overlap = min(overlap, budget // 4)
    chunks, metadata = [], []
    for segment in segments:
        text, start = segment["text"], 0
        while start < len(text):
            window = text[start : start + MAX_PASSAGE_CHARACTERS]
            if not window.strip():
                start += len(window)
                continue
            offsets = tokenizer(
                window,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
            )["offset_mapping"]
            offsets = [(a, b) for a, b in offsets if b > a]
            if not offsets:
                raise ValueError("Tokenizer produced no offsets for nonempty text")
            end = offsets[budget][0] if len(offsets) > budget else len(window)
            boundaries = [
                m.end() for m in re.finditer(r"\n\s*\n|[.!?](?=\s)", window[:end])
            ]
            if start + end < len(text) and boundaries and boundaries[-1] > end // 2:
                end = boundaries[-1]

            def count(stop, window=window):
                return len(
                    tokenizer(window[:stop], add_special_tokens=True, truncation=False)[
                        "input_ids"
                    ]
                )

            while count(end) > limit:
                earlier = [a for a, _ in offsets if 0 < a < end]
                if not earlier:
                    raise ValueError("A token cannot fit within the sequence limit")
                end = earlier[-1]
            if end <= 0 or not window[:end].strip():
                raise ValueError("Tokenizer produced an empty passage")
            chunk = window[:end]
            chunks.append(chunk)
            metadata.append(
                {
                    **{k: v for k, v in segment.items() if k != "text"},
                    "start": start,
                    "end": start + end,
                    "token_count": count(end),
                    "text_digest": hashlib.sha256(chunk.encode()).hexdigest(),
                    "tokenizer_version": fingerprint,
                    "embedding_version": fingerprint,
                    "chunking_version": "token-char-v2",
                    "alignment": "retained_page_text",
                }
            )
            if start + end == len(text):
                break
            consumed = sum(b <= end for _, b in offsets)
            next_offset = offsets[consumed - overlap][0] if consumed > overlap else end
            start += next_offset if 0 < next_offset <= end else end
    return chunks, metadata

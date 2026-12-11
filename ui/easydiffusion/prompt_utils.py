import re


# Convert only at the conditioning boundary. Providers keep their existing BREAK
# implementation, while the editor, API request and task history use semicolons.
_PROMPT_BREAKS = re.compile(r"(<[^<>\r\n]*>)|(\\[^\r\n])|[ \t]*;[ \t]*")


def _prepare_clip_breaks(prompt: str) -> str:
    def replace(match: re.Match) -> str:
        reference, escaped = match.groups()
        if reference is not None:
            return reference
        if escaped is not None:
            return ";" if escaped == r"\;" else escaped
        return " BREAK "

    return _PROMPT_BREAKS.sub(replace, prompt).strip()


def _combine_prompt_for_clip(visible_prompt: str, hidden_embedding_prompt: str) -> str:
    visible = (visible_prompt or "").strip()
    hidden = (hidden_embedding_prompt or "").strip()

    if not hidden:
        return visible
    if not visible:
        return hidden

    separator = " " if visible.endswith(",") else ", "
    return f"{visible}{separator}{hidden}"


def combine_positive_prompt_for_clip(prompt: str, hidden_positive_prompt: str) -> str:
    """Append embedding-only positive text at the CLIP encoding boundary."""
    return _prepare_clip_breaks(_combine_prompt_for_clip(prompt, hidden_positive_prompt))


def combine_negative_prompt_for_clip(negative_prompt: str, hidden_negative_prompt: str) -> str:
    """Append embedding-only negative text at the CLIP encoding boundary."""
    return _prepare_clip_breaks(_combine_prompt_for_clip(negative_prompt, hidden_negative_prompt))

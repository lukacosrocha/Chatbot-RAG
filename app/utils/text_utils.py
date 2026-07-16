"""Small text-processing helpers used across the project."""


def clean_text(text: str) -> str:
    """Normalise whitespace, strip NUL bytes, collapse blank lines."""
    import re
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)          # collapse horizontal space
    text = re.sub(r"\n{3,}", "\n\n", text)        # collapse 3+ newlines to 2
    return text.strip()


def truncate(text: str, max_len: int = 300) -> str:
    """Return first *max_len* characters plus ellipsis if truncated."""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "…"

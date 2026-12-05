"""Text formatting for list views."""


def truncate(text: str, limit: int) -> str:
    """Shorten ``text`` to at most ``limit`` characters.

    Text that already fits is returned unchanged. Longer text is cut and ends with
    three dots, and the result is exactly ``limit`` characters long, dots included.
    ``limit`` must be at least 3, otherwise ValueError is raised.
    """
    if limit < 3:
        raise ValueError("limit must be at least 3")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."

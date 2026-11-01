import re

def tokenize(text: str) -> list[str]:
    """Lowercase and keep only word characters, so 'Pasal 48?' -> ['pasal', '48']."""
    return re.findall(r"\w+", text.lower())

import re

def clean_text(text: str) -> str:
    """
    Очистка тексту:
    - переведення у нижній регістр
    - видалення пунктуації
    - нормалізація пробілів
    """

    # нижній регістр
    text = text.lower()

    # видалення пунктуації
    text = re.sub(r"[^\w\s]", "", text)

    # нормалізація пробілів
    text = re.sub(r"\s+", " ", text)

    return text.strip()
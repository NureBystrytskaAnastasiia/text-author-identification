import random


def _get_hash_params(num_hashes, seed=42):
    """
    Генерує фіксований набір параметрів (a, b) для хеш-функцій.
    Seed фіксований — щоб підписи різних документів були сумісними.
    """
    rng = random.Random(seed)
    max_hash = 2**32 - 1
    params = []
    for _ in range(num_hashes):
        a = rng.randint(1, max_hash)
        b = rng.randint(0, max_hash)
        params.append((a, b))
    return params


# Кешуємо параметри для стандартного розміру
_CACHED_PARAMS = {}


def minhash_signature(shingles, num_hashes=50, seed=42):
    """
    Будує MinHash підпис для набору шинглів.
    Використовує фіксовані хеш-параметри (seed), щоб підписи
    різних документів можна було коректно порівнювати.
    """
    key = (num_hashes, seed)
    if key not in _CACHED_PARAMS:
        _CACHED_PARAMS[key] = _get_hash_params(num_hashes, seed)
    params = _CACHED_PARAMS[key]

    max_hash = 2**32 - 1
    signatures = []

    for a, b in params:
        min_hash = max_hash
        for shingle in shingles:
            h = (a * hash(shingle) + b) % max_hash
            if h < min_hash:
                min_hash = h
        signatures.append(min_hash)

    return signatures


def minhash_similarity(sig1, sig2):
    """
    Оцінка схожості Jaccard через MinHash підписи.
    Коректно працює лише якщо підписи побудовані з однаковим seed.
    """
    if not sig1 or not sig2:
        return 0.0
    matches = sum(1 for a, b in zip(sig1, sig2) if a == b)
    return matches / len(sig1)
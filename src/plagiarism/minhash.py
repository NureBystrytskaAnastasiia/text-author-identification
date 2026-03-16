import random

def minhash_signature(shingles, num_hashes=50):

    max_hash = 2**32 - 1
    signatures = []

    for _ in range(num_hashes):

        a = random.randint(1, max_hash)
        b = random.randint(0, max_hash)

        min_hash = max_hash

        for shingle in shingles:

            h = (a * hash(shingle) + b) % max_hash

            if h < min_hash:
                min_hash = h

        signatures.append(min_hash)

    return signatures


def minhash_similarity(sig1, sig2):

    matches = 0

    for a, b in zip(sig1, sig2):
        if a == b:
            matches += 1

    return matches / len(sig1)
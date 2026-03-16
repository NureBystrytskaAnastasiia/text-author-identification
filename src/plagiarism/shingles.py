def create_shingles(tokens, k=3):

    shingles = set()

    for i in range(len(tokens) - k + 1):

        shingle = tuple(tokens[i:i+k])

        shingles.add(shingle)

    return shingles
def jaccard_similarity(set1, set2):

    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))

    if union == 0:
        return 0

    return intersection / union

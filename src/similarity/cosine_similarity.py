from sklearn.metrics.pairwise import cosine_similarity


def compute_similarity(tfidf_matrix):

    similarity_matrix = cosine_similarity(tfidf_matrix)

    return similarity_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(texts):

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(texts)

    return vectorizer, tfidf_matrix
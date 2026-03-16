import re
from collections import Counter
from nltk.tokenize import word_tokenize
from nltk.util import ngrams
from nltk.corpus import stopwords


stop_words = set(stopwords.words('russian'))


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    return word_tokenize(text)


def remove_stopwords(tokens):
    return [word for word in tokens if word not in stop_words]


def generate_ngrams(tokens, n=3):
    return list(ngrams(tokens, n))


def word_frequency(tokens):
    return Counter(tokens)


def ngram_frequency(ngrams_list):
    return Counter(ngrams_list)


def preprocess(text):

    text = clean_text(text)

    tokens = tokenize(text)

    tokens = remove_stopwords(tokens)

    trigrams = generate_ngrams(tokens, 3)

    word_freq = word_frequency(tokens)

    ngram_freq = ngram_frequency(trigrams)

    return tokens, trigrams, word_freq, ngram_freq
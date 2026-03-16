import os
from src.preprocessing.preprocessor import preprocess


def process_corpus(data_path="data/raw"):

    corpus_results = []

    for author in os.listdir(data_path):

        author_path = os.path.join(data_path, author)

        if os.path.isdir(author_path):

            for file in os.listdir(author_path):

                file_path = os.path.join(author_path, file)

                with open(file_path, "r", encoding="utf-8") as f:

                    text = f.read()

                    tokens, ngrams_list, word_freq, ngram_freq = preprocess(text)

                    corpus_results.append({
                        "author": author,
                        "file": file,
                        "tokens": tokens,
                        "word_freq": word_freq,
                        "ngram_freq": ngram_freq
                    })

    return corpus_results
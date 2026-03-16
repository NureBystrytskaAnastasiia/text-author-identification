from src.preprocessing.process_corpus import process_corpus

results = process_corpus()

print("Кількість оброблених текстів:", len(results))

print("\nПерший текст:")
print("Автор:", results[0]["author"])
print("Файл:", results[0]["file"])

print("\nТоп слова:")
print(results[0]["word_freq"].most_common(10))

print("\nТоп 3-грами:")
print(results[0]["ngram_freq"].most_common(10))
from src.algorithms.kmp import kmp_search

text = "life is beautiful and life is interesting"
pattern = "life"

positions = kmp_search(text, pattern)

print("Знайдено на позиціях:", positions)
print("Кількість входжень:", len(positions))
from src.algorithms.rabin_karp import rabin_karp_search

text = "life is beautiful and life is interesting"
pattern = "life"

positions = rabin_karp_search(text, pattern)

print("Rabin-Karp positions:", positions)
from src.algorithms.levenshtein import levenshtein_distance

a = "кот"
b = "кіт"

distance = levenshtein_distance(a, b)

print("Levenshtein distance:", distance)
from src.preprocessing.process_corpus import process_corpus
from src.similarity.tfidf_model import build_tfidf
from src.similarity.cosine_similarity import compute_similarity

results = process_corpus()

texts = [" ".join(r["tokens"]) for r in results]
authors = [r["author"] for r in results]

vectorizer, tfidf_matrix = build_tfidf(texts)

similarity_matrix = compute_similarity(tfidf_matrix)

print("TF-IDF matrix shape:", tfidf_matrix.shape)

print("\nSimilarity between first two texts:")
print(similarity_matrix[0][1])
from src.algorithms.hash_table import HashTableChaining, HashTableLinear


words = ["text", "analysis", "algorithm", "text", "python"]

chain_table = HashTableChaining()

for w in words:
    chain_table.insert(w)

print("Search 'python' (chaining):", chain_table.search("python"))


linear_table = HashTableLinear()

for w in words:
    linear_table.insert(w)

print("Search 'python' (linear probing):", linear_table.search("python"))
from src.plagiarism.shingles import create_shingles, jaccard_similarity


tokens1 = ["this", "is", "a", "simple", "text", "example"]
tokens2 = ["this", "is", "a", "different", "text", "example"]

shingles1 = create_shingles(tokens1, 3)
shingles2 = create_shingles(tokens2, 3)

similarity = jaccard_similarity(shingles1, shingles2)

print("Shingle similarity:", similarity)
from src.plagiarism.minhash import minhash_signature, minhash_similarity

sig1 = minhash_signature(shingles1)
sig2 = minhash_signature(shingles2)

similarity = minhash_similarity(sig1, sig2)

print("MinHash similarity:", similarity)
from src.plagiarism.lsh import lsh

signatures = [sig1, sig2]

buckets = lsh(signatures)

print("LSH buckets:", buckets)
from src.algorithms.huffman import huffman_compress, compression_ratio

text = texts[0]

encoded, codes = huffman_compress(text)

ratio = compression_ratio(text, encoded)

print("Huffman compression ratio:", ratio)
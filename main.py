"""
Головний пайплайн: визначення авторства тексту.
Розділи 4–7 технічного завдання.
"""

import random
import time
from collections import defaultdict

from src.preprocessing.process_corpus import process_corpus
from src.authorship.author_detector import AuthorDetector
from src.similarity.tfidf_model import build_tfidf
from src.similarity.cosine_similarity import compute_similarity
from src.algorithms.kmp import kmp_search
from src.algorithms.kmp_automaton import automaton_search
from src.algorithms.rabin_karp import rabin_karp_search
from src.algorithms.huffman import huffman_compress, compression_ratio
from src.algorithms.lz77 import lz77_compress, compression_ratio_lz77
from src.plagiarism.minhash import minhash_signature, minhash_similarity
from src.plagiarism.shingles import create_shingles, jaccard_similarity
from src.plagiarism.lsh import lsh

# ──────────────────────────────────────────────
# 1. Завантаження корпусу
# ──────────────────────────────────────────────
print("=" * 65)
print("  Завантаження корпусу...")
print("=" * 65)

corpus = process_corpus()
print(f"Завантажено текстів: {len(corpus)}")

# ──────────────────────────────────────────────
# 2. Розділення на train / test (80 / 20)
# ──────────────────────────────────────────────
random.seed(42)

by_author = defaultdict(list)
for doc in corpus:
    by_author[doc["author"]].append(doc)

train_corpus, test_corpus = [], []
for author, docs in by_author.items():
    random.shuffle(docs)
    split = max(1, int(len(docs) * 0.8))
    train_corpus.extend(docs[:split])
    test_corpus.extend(docs[split:])

print(f"Train: {len(train_corpus)} | Test: {len(test_corpus)}")

# ──────────────────────────────────────────────
# 3. Навчання детектора
# ──────────────────────────────────────────────
print("\nНавчання AuthorDetector...")
detector = AuthorDetector()
detector.fit(train_corpus)
print("Готово.")

# ──────────────────────────────────────────────
# 4. Оцінка якості (accuracy / precision / recall)
# ──────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Розділ 5: Оцінка якості алгоритму")
print("=" * 65)

authors = list(by_author.keys())
tp_per_author = defaultdict(int)
fp_per_author = defaultdict(int)
fn_per_author = defaultdict(int)
correct = 0

for doc in test_corpus:
    true_author = doc["author"]
    predicted, _ = detector.predict_from_tokens(doc["tokens"])
    if predicted == true_author:
        correct += 1
        tp_per_author[true_author] += 1
    else:
        fp_per_author[predicted] += 1
        fn_per_author[true_author] += 1

accuracy = correct / len(test_corpus) if test_corpus else 0
print(f"\nAccuracy: {accuracy:.4f}  ({correct}/{len(test_corpus)})\n")

print(f"{'Автор':<20} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 55)
for author in sorted(authors):
    tp = tp_per_author[author]
    fp = fp_per_author[author]
    fn = fn_per_author[author]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    print(f"{author:<20} {precision:>10.4f} {recall:>10.4f} {f1:>10.4f}")

# ──────────────────────────────────────────────
# 5. Матриця косинусних відстаней між авторами
# ──────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Розділ 6: Матриця косинусних відстаней між авторами")
print("=" * 65)

author_list = detector.authors_order
author_docs = [
    " ".join(t for tokens in detector.author_texts[a] for t in tokens)
    for a in author_list
]
_, tfidf_matrix = build_tfidf(author_docs)
sim_matrix = compute_similarity(tfidf_matrix)

header = f"{'':20}" + "".join(f"{a[:8]:>10}" for a in author_list)
print(header)
print("-" * len(header))
for i, author in enumerate(author_list):
    row = f"{author:<20}" + "".join(f"{sim_matrix[i][j]:>10.4f}" for j in range(len(author_list)))
    print(row)

# ──────────────────────────────────────────────
# 6. Визначення автора тестового тексту
# ──────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Розділ 6: Визначення автора тестового тексту")
print("=" * 65)

sample_doc = test_corpus[0]
true_author = sample_doc["author"]
print(f"Справжній автор: {true_author}")

predicted_author, report = detector.predict_from_tokens(sample_doc["tokens"])
detector.print_report(report)

# ──────────────────────────────────────────────
# 7. Додаткове дослідження
# ──────────────────────────────────────────────

# ── 7.1: Вплив довжини n-грам на схожість ──
print("=" * 65)
print("  Розділ 7.1: Точність при різних довжинах n-грам")
print("=" * 65)

author_names = list(by_author.keys())
author_a = author_names[0]
author_b = author_names[1]

# Об'єднуємо всі токени кожного автора — так шинглів достатньо для порівняння
# (окремі твори по ~500 токенів занадто малі для ненульового Jaccard)
combined_a1 = []
combined_a2 = []
combined_b  = []
docs_a = by_author[author_a]
docs_b = by_author[author_b]

# Перша половина творів автора A vs друга половина
half_a = len(docs_a) // 2
for doc in docs_a[:half_a]:
    combined_a1.extend(doc["tokens"])
for doc in docs_a[half_a:]:
    combined_a2.extend(doc["tokens"])
for doc in docs_b:
    combined_b.extend(doc["tokens"])

print(f"  Автор A: {author_a} ({len(combined_a1)} + {len(combined_a2)} токенів)")
print(f"  Автор B: {author_b} ({len(combined_b)} токенів)\n")
print(f"  {'n':>4} | {'Шинглів (A)':>12} | {'Jaccard (A1 vs A2)':>20} | {'Jaccard (A vs B)':>18}")
print("  " + "-" * 63)

for n in [2, 3, 4, 5]:
    s_a1 = create_shingles(combined_a1, k=n)
    s_a2 = create_shingles(combined_a2, k=n)
    s_b  = create_shingles(combined_b,  k=n)
    jac_same = jaccard_similarity(s_a1, s_a2)
    jac_diff = jaccard_similarity(s_a1, s_b)
    print(f"  {n:>4} | {len(s_a1):>12} | {jac_same:>20.6f} | {jac_diff:>18.6f}")

print(f"\n  Висновок: при n=2 більше збігів між текстами (більший Jaccard),")
print(f"  при n=4-5 шингли унікальніші — краще розрізняють авторів.")

# ── 7.2: Швидкість алгоритмів пошуку рядків ──
print("\n" + "=" * 65)
print("  Розділ 7.2: Швидкість алгоритмів пошуку рядків")
print("=" * 65)

# Беремо найдовший текст для репрезентативного тесту
longest = max(train_corpus, key=lambda d: len(d["tokens"]))
search_text = " ".join(longest["tokens"])
pattern = " ".join(longest["tokens"][100:105])  # фраза з середини тексту

RUNS = 5

t0 = time.perf_counter()
for _ in range(RUNS):
    kmp_result = kmp_search(search_text, pattern)
kmp_time = (time.perf_counter() - t0) / RUNS

t0 = time.perf_counter()
for _ in range(RUNS):
    auto_result = automaton_search(search_text, pattern)
auto_time = (time.perf_counter() - t0) / RUNS

t0 = time.perf_counter()
for _ in range(RUNS):
    rk_result = rabin_karp_search(search_text, pattern)
rk_time = (time.perf_counter() - t0) / RUNS

print(f"  Текст: {len(search_text)} символів")
print(f"  Патерн: '{pattern}'")
print(f"  {'Алгоритм':<15} {'Час (мс)':>10} {'Входжень':>10}")
print("  " + "-" * 38)
print(f"  {'KMP':<15} {kmp_time*1000:>10.3f} {len(kmp_result):>10}")
print(f"  {'КМП-автомат':<15} {auto_time*1000:>10.3f} {len(auto_result):>10}")
print(f"  {'Rabin-Karp':<15} {rk_time*1000:>10.3f} {len(rk_result):>10}")

times = {"KMP": kmp_time, "КМП-автомат": auto_time, "Rabin-Karp": rk_time}
fastest = min(times, key=times.get)
print(f"\n  Найшвидший: {fastest}")

# ── 7.3: Ефективність MinHash та LSH ──
print("\n" + "=" * 65)
print("  Розділ 7.3: Ефективність MinHash та LSH")
print("=" * 65)

# Схожі документи: два фрагменти одного тексту з великим перекриттям
long_doc = max(train_corpus, key=lambda d: len(d["tokens"]))
half    = len(long_doc["tokens"]) // 2
overlap = 300
frag1 = long_doc["tokens"][:half + overlap]
frag2 = long_doc["tokens"][half - overlap:]

s1   = create_shingles(frag1, k=3)
s2   = create_shingles(frag2, k=3)
sig1 = minhash_signature(s1, num_hashes=100)
sig2 = minhash_signature(s2, num_hashes=100)

exact_same   = jaccard_similarity(s1, s2)
minhash_same = minhash_similarity(sig1, sig2)

# Різні документи: перші тексти двох різних авторів
td1  = list(by_author.values())[0][0]["tokens"]
td2  = list(by_author.values())[1][0]["tokens"]
sd1  = create_shingles(td1, k=3)
sd2  = create_shingles(td2, k=3)
sgd1 = minhash_signature(sd1, num_hashes=100)
sgd2 = minhash_signature(sd2, num_hashes=100)

exact_diff   = jaccard_similarity(sd1, sd2)
minhash_diff = minhash_similarity(sgd1, sgd2)

print(f"  {'Пара документів':<35} {'Jaccard':>10} {'MinHash':>10} {'Похибка':>10}")
print("  " + "-" * 68)
print(f"  {'Фрагменти одного тексту (overlap=300)':<35} {exact_same:>10.4f} {minhash_same:>10.4f} {abs(exact_same-minhash_same):>10.4f}")
print(f"  {'Тексти різних авторів':<35} {exact_diff:>10.4f} {minhash_diff:>10.4f} {abs(exact_diff-minhash_diff):>10.4f}")

# LSH — тестуємо різні значення bands
print(f"\n  LSH (порогова схожість залежить від bands):")
print(f"  {'bands':>8} | {'rows':>6} | {'Схожі в кошику':>16} | {'Різні в кошику':>16}")
print("  " + "-" * 55)
all_sigs = [sig1, sig2, sgd1, sgd2]
for bands in [5, 10, 20, 25]:
    rows_per_band = 100 // bands
    if rows_per_band < 1:
        continue
    buckets = lsh(all_sigs, bands=bands)
    in_same  = any(0 in v and 1 in v for v in buckets.values())
    in_diff  = any(0 in v and 2 in v for v in buckets.values())
    print(f"  {bands:>8} | {rows_per_band:>6} | {str(in_same):>16} | {str(in_diff):>16}")

print(f"\n  Висновок: більше bands = нижчий поріг схожості = більше кандидатів.")
print(f"  MinHash ефективно апроксимує Jaccard з малою похибкою.")

# ──────────────────────────────────────────────
# Розділ 6 (додатково): Кластеризація авторів
# ──────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Розділ 6: Кластеризація авторів (ієрархічна)")
print("=" * 65)

# Проста ієрархічна кластеризація на основі косинусної матриці
# без зовнішніх бібліотек (pure Python)
import copy

def hierarchical_clustering(labels, sim_matrix):
    """
    Агломеративна кластеризація (single linkage) на основі матриці схожості.
    Повертає dendrogramm у вигляді списку кроків злиття.
    """
    n = len(labels)
    # Відстань = 1 - схожість
    dist = [[1.0 - sim_matrix[i][j] for j in range(n)] for i in range(n)]
    
    clusters = {i: [labels[i]] for i in range(n)}
    active = set(range(n))
    steps = []

    for _ in range(n - 1):
        # Знаходимо два найближчі кластери
        best_i, best_j, best_d = -1, -1, float('inf')
        active_list = sorted(active)
        for ii in range(len(active_list)):
            for jj in range(ii + 1, len(active_list)):
                ci, cj = active_list[ii], active_list[jj]
                if dist[ci][cj] < best_d:
                    best_d = dist[ci][cj]
                    best_i, best_j = ci, cj

        merged = clusters[best_i] + clusters[best_j]
        steps.append((clusters[best_i], clusters[best_j], round(best_d, 4)))

        # Оновлюємо відстані (single linkage: min)
        for k in active:
            if k != best_i and k != best_j:
                dist[best_i][k] = dist[k][best_i] = min(dist[best_i][k], dist[best_j][k])

        clusters[best_i] = merged
        active.discard(best_j)

    return steps

steps = hierarchical_clustering(author_list, sim_matrix.tolist())

print(f"\n  Кроки злиття (від найближчих до найдальших):\n")
print(f"  {'Крок':>5} | {'Кластер A':<25} | {'Кластер B':<25} | {'Відстань':>10}")
print("  " + "-" * 72)
for i, (ca, cb, d) in enumerate(steps, 1):
    a_str = "+".join(ca)[:23]
    b_str = "+".join(cb)[:23]
    print(f"  {i:>5} | {a_str:<25} | {b_str:<25} | {d:>10.4f}")

# ──────────────────────────────────────────────
# Розділ 3.5: Алгоритми архівування
# ──────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Розділ 3.5: Алгоритми архівування (Huffman vs LZ77)")
print("=" * 65)

print(f"\n  {'Автор':<20} {'Huffman':>10} {'LZ77':>10} {'Краще':>10}")
print("  " + "-" * 55)

for author in author_list:
    # Об'єднуємо всі токени автора
    combined_text = " ".join(
        t for tokens in detector.author_texts[author] for t in tokens
    )
    if not combined_text:
        continue

    # Обмежуємо 2000 символів для швидкості LZ77
    sample = combined_text[:2000]

    _, codes = huffman_compress(sample)
    huff_ratio = compression_ratio(sample, "".join(codes[c] for c in sample))
    lz_ratio   = compression_ratio_lz77(sample)

    better = "Huffman" if huff_ratio < lz_ratio else "LZ77"
    print(f"  {author:<20} {huff_ratio:>10.4f} {lz_ratio:>10.4f} {better:>10}")

print(f"\n  Коефіцієнт < 1.0 = стиснення ефективне.")
print(f"  Гіпотеза ТЗ: тексти одного автора стискаються ефективніше разом.")

print("\n" + "=" * 65)
print("  Пайплайн завершено.")
print("=" * 65)
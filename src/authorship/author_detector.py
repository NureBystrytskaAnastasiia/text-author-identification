from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing.preprocessor import preprocess
from src.plagiarism.shingles import create_shingles, jaccard_similarity
from src.plagiarism.minhash import minhash_signature, minhash_similarity
from src.algorithms.levenshtein import levenshtein_distance


class AuthorDetector:
    """
    Визначає ймовірного автора невідомого тексту за 4 метриками:
    1. TF-IDF + косинусна схожість
    2. N-gram схожість (Jaccard) — шингли об'єднаного тексту автора
    3. Відстань Левенштейна (нормалізована)
    4. MinHash схожість (пошук плагіату)
    Автор визначається за найбільшою сумарною подібністю.
    """

    def __init__(self):
        self.vectorizer      = TfidfVectorizer()
        self.author_texts    = {}   # author -> список рядків токенів (по тексту)
        self.author_shingles = {}   # author -> shingles об'єднаного тексту
        self.author_minhash  = {}   # author -> minhash підпис об'єднаного тексту
        self.author_repr     = {}   # author -> короткий repr для Левенштейна
        self.tfidf_matrix    = None
        self.authors_order   = []
        self.fitted          = False

    def fit(self, corpus):
        """
        Навчити детектор на корпусі.
        corpus — список словників: {"author", "tokens", ...}
        """
        grouped_tokens = defaultdict(list)

        for doc in corpus:
            grouped_tokens[doc["author"]].append(doc["tokens"])

        self.author_texts  = grouped_tokens
        self.authors_order = list(grouped_tokens.keys())

        for author in self.authors_order:
            # Об'єднуємо всі токени автора в один список
            all_tokens = []
            for tokens in self.author_texts[author]:
                all_tokens.extend(tokens)

            # Шингли та MinHash будуємо з об'єднаного тексту
            self.author_shingles[author] = create_shingles(all_tokens, k=3)
            self.author_minhash[author]  = minhash_signature(
                self.author_shingles[author], num_hashes=100
            )
            # Repr для Левенштейна — перші 300 символів об'єднаного тексту
            self.author_repr[author] = " ".join(all_tokens)[:300]

        # TF-IDF матриця (один документ на автора — об'єднані тексти)
        author_docs = [
            " ".join(t for tokens in self.author_texts[a] for t in tokens)
            for a in self.authors_order
        ]
        self.vectorizer.fit(author_docs)
        self.tfidf_matrix = self.vectorizer.transform(author_docs)
        self.fitted = True

    # ------------------------------------------------------------------
    # Крок 1: косинусна схожість TF-IDF
    # ------------------------------------------------------------------
    def _cosine_scores(self, tokens_str):
        vec = self.vectorizer.transform([tokens_str])
        raw = cosine_similarity(vec, self.tfidf_matrix)[0]
        return {self.authors_order[i]: float(raw[i]) for i in range(len(self.authors_order))}

    # ------------------------------------------------------------------
    # Крок 2: n-gram схожість з об'єднаним текстом автора
    # Overlap coefficient: |A∩B| / min(|A|,|B|)
    # Справедливіше ніж Jaccard коли один набір значно більший
    # ------------------------------------------------------------------
    def _ngram_scores(self, tokens):
        unknown_shingles = create_shingles(tokens, k=3)
        scores = {}
        for author in self.authors_order:
            author_sh = self.author_shingles[author]
            intersection = len(unknown_shingles & author_sh)
            denom = min(len(unknown_shingles), len(author_sh))
            scores[author] = intersection / denom if denom > 0 else 0.0
        return scores

    # ------------------------------------------------------------------
    # Крок 3: відстань Левенштейна (нормалізована)
    # ------------------------------------------------------------------
    def _levenshtein_scores(self, tokens_str):
        unknown_repr = tokens_str[:300]
        scores = {}
        for author in self.authors_order:
            dist = levenshtein_distance(unknown_repr, self.author_repr[author])
            max_len = max(len(unknown_repr), len(self.author_repr[author]), 1)
            scores[author] = 1.0 - dist / max_len
        return scores

    # ------------------------------------------------------------------
    # Крок 4: MinHash схожість
    # Нормалізуємо: divide by expected max to scale [0..1]
    # ------------------------------------------------------------------
    def _minhash_scores(self, tokens):
        unknown_shingles = create_shingles(tokens, k=3)
        unknown_sig = minhash_signature(unknown_shingles, num_hashes=100)
        raw = {}
        for author in self.authors_order:
            raw[author] = minhash_similarity(unknown_sig, self.author_minhash[author])
        max_val = max(raw.values()) if max(raw.values()) > 0 else 1.0
        return {a: v / max_val for a, v in raw.items()}

    # ------------------------------------------------------------------
    # Основний метод: predict
    # ------------------------------------------------------------------
    def predict(self, text, weights=None):
        """
        Визначити автора невідомого тексту.
        Повертає: best_author (str), report (dict)
        """
        if not self.fitted:
            raise RuntimeError("Спочатку викличте fit() з корпусом текстів.")

        if weights is None:
            weights = {"cosine": 0.4, "ngram": 0.3, "levenshtein": 0.1, "minhash": 0.2}

        tokens, _, _, _ = preprocess(text)
        tokens_str = " ".join(tokens)

        cosine_scores      = self._cosine_scores(tokens_str)
        ngram_scores       = self._ngram_scores(tokens)
        levenshtein_scores = self._levenshtein_scores(tokens_str)
        minhash_scores     = self._minhash_scores(tokens)

        combined = {}
        for author in self.authors_order:
            combined[author] = (
                weights["cosine"]      * cosine_scores[author] +
                weights["ngram"]       * ngram_scores[author] +
                weights["levenshtein"] * levenshtein_scores[author] +
                weights["minhash"]     * minhash_scores[author]
            )

        best_author = max(combined, key=combined.get)

        return best_author, {
            "best_author":        best_author,
            "scores":             combined,
            "cosine_scores":      cosine_scores,
            "ngram_scores":       ngram_scores,
            "levenshtein_scores": levenshtein_scores,
            "minhash_scores":     minhash_scores,
        }

    def predict_from_tokens(self, tokens, weights=None):
        """
        Визначити автора коли токени вже підготовлені (не потребують preprocess).
        """
        if not self.fitted:
            raise RuntimeError("Спочатку викличте fit() з корпусом текстів.")

        if weights is None:
            weights = {"cosine": 0.4, "ngram": 0.3, "levenshtein": 0.1, "minhash": 0.2}

        tokens_str = " ".join(tokens)

        cosine_scores      = self._cosine_scores(tokens_str)
        ngram_scores       = self._ngram_scores(tokens)
        levenshtein_scores = self._levenshtein_scores(tokens_str)
        minhash_scores     = self._minhash_scores(tokens)

        combined = {}
        for author in self.authors_order:
            combined[author] = (
                weights["cosine"]      * cosine_scores[author] +
                weights["ngram"]       * ngram_scores[author] +
                weights["levenshtein"] * levenshtein_scores[author] +
                weights["minhash"]     * minhash_scores[author]
            )

        best_author = max(combined, key=combined.get)

        return best_author, {
            "best_author":        best_author,
            "scores":             combined,
            "cosine_scores":      cosine_scores,
            "ngram_scores":       ngram_scores,
            "levenshtein_scores": levenshtein_scores,
            "minhash_scores":     minhash_scores,
        }

    # ------------------------------------------------------------------
    # Вивід результатів
    # ------------------------------------------------------------------
    def print_report(self, report):
        print(f"\n{'='*65}")
        print(f"  Визначений автор: {report['best_author'].upper()}")
        print(f"{'='*65}")
        print(f"\n{'Автор':<20} {'Косинус':>9} {'N-gram':>9} {'Левенш.':>9} {'MinHash':>9} {'Разом':>9}")
        print("-" * 65)
        for author, score in sorted(report["scores"].items(), key=lambda x: x[1], reverse=True):
            print(
                f"{author:<20}"
                f"{report['cosine_scores'][author]:>9.4f}"
                f"{report['ngram_scores'][author]:>9.4f}"
                f"{report['levenshtein_scores'][author]:>9.4f}"
                f"{report['minhash_scores'][author]:>9.4f}"
                f"{score:>9.4f}"
            )
        print()
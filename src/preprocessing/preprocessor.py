import re
from collections import Counter
from nltk.tokenize import word_tokenize
from nltk.util import ngrams

# Українські стоп-слова (власний словник, бо NLTK не має української мови)
UKRAINIAN_STOPWORDS = {
    "і", "й", "та", "або", "але", "що", "як", "це", "він", "вона", "воно",
    "вони", "ми", "ви", "я", "ти", "його", "її", "їх", "їхній", "наш",
    "ваш", "мій", "твій", "свій", "себе", "собі", "сам", "сама", "саме",
    "самі", "той", "та", "те", "ті", "цей", "ця", "це", "ці", "який",
    "яка", "яке", "які", "котрий", "котра", "котре", "котрі", "хто", "що",
    "чого", "кому", "ким", "чим", "де", "куди", "звідки", "коли", "поки",
    "до", "від", "у", "в", "на", "по", "за", "під", "над", "між", "через",
    "про", "для", "без", "при", "після", "перед", "під", "із", "зі", "з",
    "об", "біля", "коло", "навколо", "серед", "проти", "не", "ні", "так",
    "вже", "ще", "тільки", "лише", "навіть", "саме", "також", "теж",
    "дуже", "більш", "менш", "більше", "менше", "дещо", "все", "всі",
    "всього", "всьому", "всім", "інший", "інша", "інше", "інші", "кожен",
    "кожна", "кожне", "кожні", "весь", "вся", "все", "всі", "один", "одна",
    "одне", "одні", "два", "три", "був", "була", "було", "були", "є", "бути",
    "буде", "будуть", "буду", "будеш", "мати", "має", "мав", "мала", "мали",
    "щоб", "хоч", "хоча", "якщо", "коли", "бо", "тому", "тоді", "тут",
    "там", "ось", "он", "ото", "то", "ж", "же", "б", "би", "ай", "ех",
    "а", "о", "е", "ну"
}

stop_words = UKRAINIAN_STOPWORDS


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
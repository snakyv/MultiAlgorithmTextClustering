import re
from typing import Tuple
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk

# Спроба завантажити необхідні ресурси NLTK (якщо користувач захоче розширити препроцесинг)
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

NON_WORDS = re.compile(r"[^\w\s]", flags=re.UNICODE)

def _simple_preprocessor(text: str) -> str:
    # Нижній регістр, видалення пунктуації, цифр — для чистоти
    text = text.lower()
    text = NON_WORDS.sub(" ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def vectorize_texts(docs) -> Tuple[sparse.csr_matrix, TfidfVectorizer]:
    """
    Побудова матриці ознак TF-IDF. Це аналог RapidMiner:
    Transform Cases + Tokenize + Filter Stopwords + WordVector(TF-IDF).
    """
    vec = TfidfVectorizer(
        preprocessor=_simple_preprocessor,
        stop_words="english",          # англійські стоп-слова
        ngram_range=(1, 2),            # уніграми+біграми дають кращий сигнал
        min_df=2                        # рідкісні терми ігноруємо
    )
    X = vec.fit_transform(docs)
    return X, vec

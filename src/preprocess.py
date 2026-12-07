"""Text preprocessing aligned with Stein et al. (2026) and Nousiainen et al. (2024)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, List, Optional, Sequence, Set, Tuple

from nltk.stem import PorterStemmer

TOKEN_RE = re.compile(r"[a-z]{2,}")

# Comprehensive offline English stopword fallback (matches standard NLTK English stopwords)
FALLBACK_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an", "and",
    "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "couldn", "d", "did", "didn", "do", "does",
    "doesn", "doing", "don", "down", "during", "each", "few", "for", "from", "further",
    "had", "hadn", "has", "hasn", "have", "haven", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn", "it",
    "its", "itself", "just", "ll", "m", "ma", "me", "mightn", "more", "most", "mustn",
    "my", "myself", "needn", "no", "nor", "not", "now", "o", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "re", "s",
    "same", "shan", "she", "should", "shouldn", "so", "some", "such", "t", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "ve", "very", "was",
    "wasn", "we", "were", "weren", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "won", "wouldn", "y", "you", "your", "yours",
    "yourself", "yourselves",
    # Common corporate boilerplate terms
    "ltd", "limited", "inc", "corp", "plc", "company", "annual", "report", "page",
    "rs", "inr", "crore", "crores", "lakh", "lakhs", "rupees", "year", "ended",
    "march", "april", "june", "september", "december",
}

COMPANY_SUFFIXES = {
    "ltd", "limited", "inc", "corp", "corporation", "india", "indian",
    "private", "pvt", "co", "company", "industries", "enterprise", "enterprises",
}


def get_stopwords(extra_stopwords: Optional[Iterable[str]] = None) -> Set[str]:
    sw = set(FALLBACK_STOPWORDS)
    try:
        from nltk.corpus import stopwords
        sw.update(stopwords.words("english"))
    except LookupError:
        pass
    if extra_stopwords:
        sw.update(w.lower().strip() for w in extra_stopwords if w)
    return sw


class TextPreprocessor:
    """Lowercase, strip numbers/punctuation, remove stopwords & firm name, stem, and prune vocab."""

    def __init__(
        self,
        use_stemming: bool = True,
        max_vocab: int = 100_000,
        max_df_ratio: float = 0.90,
        min_df: int = 4,
        extra_stopwords: Optional[Iterable[str]] = None,
    ) -> None:
        self.use_stemming = use_stemming
        self.max_vocab = max_vocab
        self.max_df_ratio = max_df_ratio
        self.min_df = min_df
        self.stopwords = get_stopwords(extra_stopwords)
        self.stemmer = PorterStemmer() if use_stemming else None
        self.vocab: Optional[Set[str]] = None

    def _stem(self, token: str) -> str:
        return self.stemmer.stem(token) if self.stemmer else token

    def _company_tokens(self, company_name: str) -> Set[str]:
        raw = TOKEN_RE.findall(company_name.lower())
        cleaned = [t for t in raw if t not in COMPANY_SUFFIXES and len(t) > 2]
        return {self._stem(t) for t in cleaned}

    def tokenize_text(self, text: str, company_name: str = "") -> List[str]:
        """Clean and tokenize a single document."""
        tokens = TOKEN_RE.findall(text.lower())
        company_mask = self._company_tokens(company_name) if company_name else set()

        out: List[str] = []
        for tok in tokens:
            if tok in self.stopwords:
                continue
            stemmed = self._stem(tok)
            if stemmed in company_mask:
                continue
            out.append(stemmed)
        return out

    def fit_transform_corpus(
        self,
        texts: Sequence[str],
        company_names: Optional[Sequence[str]] = None,
    ) -> Tuple[List[List[str]], Set[str]]:
        """Tokenize all documents and prune vocabulary per Nousiainen et al. (2024)."""
        n_docs = len(texts)
        names = company_names if company_names is not None else [""] * n_docs

        tokenized_docs = [
            self.tokenize_text(txt, cname) for txt, cname in zip(texts, names)
        ]

        df_counts: Counter = Counter()
        tf_counts: Counter = Counter()
        for doc in tokenized_docs:
            tf_counts.update(doc)
            df_counts.update(set(doc))

        # Adapt min_df for small pilot corpora (< 20 documents)
        effective_min_df = self.min_df if n_docs >= 20 else min(2, max(1, n_docs // 4))
        max_df = int(self.max_df_ratio * n_docs) if n_docs >= 10 else n_docs

        eligible = [
            w for w, df in df_counts.items()
            if effective_min_df <= df <= max_df
        ]
        # Keep top max_vocab by total term frequency
        eligible.sort(key=lambda w: tf_counts[w], reverse=True)
        vocab = set(eligible[: self.max_vocab])
        self.vocab = vocab

        pruned_docs = [[w for w in doc if w in vocab] for doc in tokenized_docs]
        return pruned_docs, vocab

    def transform_reference(self, text: str) -> List[str]:
        """Tokenize reference textbook and align to fitted vocabulary if available."""
        tokens = self.tokenize_text(text, company_name="")
        if self.vocab is not None:
            tokens = [w for w in tokens if w in self.vocab]
        return tokens

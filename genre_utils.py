def genre_tokenizer(genre_list):
    """
    Identity tokenizer for TfidfVectorizer — genres are already
    split into a list (e.g. ['Action', 'Sci-Fi']), so no further
    tokenization is needed. Kept as a top-level, importable function
    (not a lambda) so it can be pickled and later unpickled safely
    from both train.py and main.py.
    """
    return genre_list


def genre_preprocessor(genre_list):
    """Identity preprocessor — skips lowercasing/accent-stripping,
    since genre tokens should be matched exactly."""
    return genre_list
from ragchat.text import clean_text, split_sentences, tokenize


def test_clean_text_rejoins_hyphenation_and_soft_wraps() -> None:
    raw = (
        "The retrieval aug-\nmented generator reads the documents that were\n"
        "given to it and answers questions about them carefully.\n\nNew paragraph."
    )
    out = clean_text(raw)
    assert "augmented" in out
    assert "documents that were given" in out
    assert out.endswith("New paragraph.")
    assert "\n\n" in out


def test_clean_text_drops_page_numbers_and_ligatures() -> None:
    assert clean_text("12\nThe ﬁrst line.") == "The first line."
    assert clean_text("Page 3 of 9\nText here.") == "Text here."


def test_clean_text_splits_headings_from_paragraphs() -> None:
    raw = (
        "Questions about anything in this handbook go to the People Operations team now.\n"
        "2. Probation\n"
        "Every new employee starts with a probation period of six months and two weeks."
    )
    out = clean_text(raw)
    assert "\n\n2. Probation\n\n" in out


def test_tokenize_stems_and_drops_stopwords() -> None:
    assert tokenize("The policies were submitted") == ["policy", "submit"]
    assert tokenize("Jupiter's moons") == ["jupiter", "moon"]
    assert tokenize("How many days") == ["day"]
    assert "gpt-4" in tokenize("GPT-4 model")


def test_split_sentences_keeps_list_numbers() -> None:
    assert split_sentences("Intro text.\n\n2. Probation starts now. It lasts six months.") == [
        "Intro text.",
        "2. Probation starts now.",
        "It lasts six months.",
    ]


def test_is_heading():
    from ragchat.text import is_heading

    assert is_heading("10. Security") and is_heading("Transformers: A Primer")
    assert not is_heading("Ganymede is the largest moon.")
    assert not is_heading("Full-time employees receive 26 days of paid leave per year")

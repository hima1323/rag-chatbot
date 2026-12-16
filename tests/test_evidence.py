from ragchat.evidence import claims_for, find_support
from ragchat.generators import ExtractiveGenerator, _has_quantity
from ragchat.types import Chunk, RetrievedChunk

PASSAGE = (
    "Jupiter\n\n"
    "Jupiter is the largest planet. By 2023, 95 moons of Jupiter had been recognised; the four "
    "largest are Io, Europa, Ganymede and Callisto. Ganymede is the largest moon in the Solar "
    "System. Saturn is famous for its rings. Uranus spins on its side."
)


def test_claims_for_picks_sentences_citing_that_source():
    text = "Ganymede is the largest moon [1]. Saturn has rings [2]. Io is volcanic [1, 2]."
    assert claims_for(text, 1) == ["Ganymede is the largest moon .", "Io is volcanic ."]
    assert claims_for(text, 2) == ["Saturn has rings .", "Io is volcanic ."]
    assert claims_for(text, 3) == []


def test_find_support_marks_only_the_best_match_with_context():
    ex = find_support(PASSAGE, ["Ganymede is the largest moon in the Solar System."])
    supported = [ex.sentences[i] for i in sorted(ex.support)]
    assert supported == ["Ganymede is the largest moon in the Solar System."]
    lo, hi = ex.window
    assert hi - lo == 3  # one neighbour on each side
    assert ex.truncated_before and ex.truncated_after


def test_find_support_handles_paraphrase_and_falls_back_to_query():
    ex = find_support(PASSAGE, ["The biggest moon is Ganymede, in the Solar System."])
    assert any("Ganymede is the largest" in ex.sentences[i] for i in ex.support)
    ex = find_support(PASSAGE, [], query="rings Saturn")
    assert [ex.sentences[i] for i in ex.support] == ["Saturn is famous for its rings."]


def test_find_support_with_nothing_in_common():
    ex = find_support(PASSAGE, [], query="sourdough starter")
    assert ex.support == set()
    assert find_support("", ["x"]).sentences == []


def _ctx(text: str) -> list[RetrievedChunk]:
    chunk = Chunk(chunk_id="c0", doc_id="d.pdf", text=text, page_start=1, page_end=1)
    return [RetrievedChunk(chunk=chunk, score=1.0, rank=1)]


def test_headings_never_enter_an_answer():
    text = "10. Security\n\nLaptops lock after five minutes. Report stolen devices within an hour."
    answer = ExtractiveGenerator().generate("security", _ctx(text))
    assert "10. Security" not in answer


def test_quantity_questions_prefer_sentences_with_amounts():
    assert _has_quantity("It lasts six months.") and _has_quantity("26 days")
    assert not _has_quantity("Probation ends after the review.")
    text = (
        "Probation ends after a review with your manager and the probation lead. "
        "The probation period is six months."
    )
    answer = ExtractiveGenerator(max_sentences=1).generate("How long is probation?", _ctx(text))
    assert "six months" in answer

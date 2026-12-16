"""Drive the Streamlit app headlessly with AppTest."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_empty_state_shows_library_and_examples() -> None:
    at = _app()
    assert [m.value for m in at.metric] == ["3", "13", str(at.metric[2].value)]
    assert any("annual leave" in b.label for b in at.button)


def test_example_question_answers_with_citation() -> None:
    at = _app()
    next(b for b in at.button if "annual leave" in b.label).click().run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "26 days" in html and 'class="cite"' in html
    assert "northwind_handbook.pdf" in html
    # The source card leads with the quoted sentence and keeps the rest one click away.
    assert 'class="ev"' in html and "26 days" in html.split('class="ev"')[1]


def test_chat_input_and_follow_up() -> None:
    at = _app()
    at.chat_input[0].set_value("How long is the probation period?").run()
    at.chat_input[0].set_value("Can it be extended?").run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "three months" in html and "searched for" in html


def test_declines_unrelated_question() -> None:
    at = _app()
    at.chat_input[0].set_value("Who won the 2022 football World Cup?").run()
    assert any("couldn't find that" in m.value for m in at.markdown)


def test_no_documents_disables_chat() -> None:
    at = _app()
    at.toggle[0].set_value(False).run()
    assert at.chat_input[0].disabled
    assert any("Add a PDF" in i.value for i in at.info)


def test_conversation_can_be_downloaded() -> None:
    at = _app()
    at.chat_input[0].set_value("Which moon is the largest in the Solar System?").run()
    assert not at.exception
    # The download button only appears once there is something to download.
    assert any(
        getattr(e, "label", "") == "Download conversation"
        for e in at.sidebar.get("download_button")
    )


def test_upload_and_remove_a_document() -> None:
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["uploads"] = {"notes.txt": b"The office plant is called Gerald."}
    at.session_state["seen_uploads"] = set()
    at.run()
    at.chat_input[0].set_value("What is the office plant called?").run()
    assert any("Gerald" in m.value for m in at.markdown)
    at.sidebar.button(key="rm-notes.txt").click().run()
    assert "notes.txt" not in at.session_state["uploads"]


def test_library_change_under_a_running_server_reloads_it() -> None:
    import streamlit as st

    at = _app()
    st._folio_library_stamp = "stale"  # type: ignore[attr-defined]
    at.chat_input[0].set_value("How tall is Olympus Mons?").run()
    assert not at.exception, at.exception
    assert "22 kilometres" in " ".join(m.value for m in at.markdown)
    assert st._folio_library_stamp != "stale"  # type: ignore[attr-defined]

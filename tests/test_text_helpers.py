from local_speech_server.speech import SentenceSplitter, strip_markdown_for_speech


def test_splitter_english_streamed():
    s = SentenceSplitter()
    assert s.feed("Hello. ") == ["Hello."]  # whitespace completes the sentence
    assert s.feed("This is e") == []
    assert s.feed("nglish. It works!") == ["This is english."]
    assert s.feed("") == []
    assert s.flush() == "It works!"


def test_splitter_emits_before_next_sentence_and_across_markdown():
    # The sentence ends as soon as its trailing whitespace arrives: no
    # lookahead for the next sentence's first letter, and markdown or
    # lowercase continuations do not hold it back.
    s = SentenceSplitter()
    out = s.feed("Sure. **Here** it is.\n- one\n- two")
    assert out == ["Sure.", "**Here** it is.", "- one"]
    assert s.flush() == "- two"

    s = SentenceSplitter()
    assert s.feed("Ready. and then") == ["Ready."]
    assert s.flush() == "and then"


def test_splitter_waits_for_whitespace_after_punctuation():
    # A period at the very end of a delta may still be part of a word
    # (e.g. a URL/version), so it waits for whitespace or an explicit
    # flush at the end of the assistant message.
    s = SentenceSplitter()
    assert s.feed("See example.") == []
    assert s.feed("com now. ") == ["See example.com now."]
    s = SentenceSplitter()
    assert s.feed("Single sentence.") == []
    assert s.flush() == "Single sentence."


def test_splitter_abbreviations_and_initialisms():
    s = SentenceSplitter()
    out = s.feed("Use e.g. this one. The U.S. team agreed. Dr. Smith said hi. Done now")
    assert out == ["Use e.g. this one.", "The U.S. team agreed.", "Dr. Smith said hi."]
    assert s.flush() == "Done now"


def test_splitter_german():
    s = SentenceSplitter()
    out = s.feed("Hallo, z. B. so geht das. Am 1. Mai ist frei. Und weiter geht es!")
    assert out == ["Hallo, z. B. so geht das.", "Am 1. Mai ist frei."]
    assert s.flush() == "Und weiter geht es!"


def test_splitter_russian_and_paragraph():
    s = SentenceSplitter()
    out = s.feed("Привет. Это русский текст!")
    assert out == ["Привет."]
    assert s.flush() == "Это русский текст!"

    s = SentenceSplitter()
    out = s.feed("Erster Absatz ohne Punkt\n\nZweiter Absatz folgt")
    assert out == ["Erster Absatz ohne Punkt"]
    assert s.flush() == "Zweiter Absatz folgt"


def test_strip_markdown_for_speech():
    md = (
        "# Title\n"
        "Some **bold** and [a link](https://example.com) plus `code`.\n"
        "```python\nprint('x')\n```\n"
        "- item one\n"
        "| a | b |\n"
        "See https://example.com/page for details."
    )
    clean = strip_markdown_for_speech(md)
    assert "Title" in clean
    assert "bold" in clean
    assert "a link" in clean
    assert "code" in clean  # inline code keeps its text
    assert "(code omitted)" in clean
    assert "print" not in clean  # fenced code contents dropped
    assert "https" not in clean
    assert "#" not in clean and "*" not in clean and "|" not in clean
    assert "item one" in clean


def test_strip_markdown_images_autolinks_emphasis_and_tildes():
    md = "![alt text](image.png) <https://auto.example/x> ~~old~~ __strong__ *emphasis*"
    clean = strip_markdown_for_speech(md)
    assert "alt text" in clean
    assert "old" in clean and "strong" in clean and "emphasis" in clean
    assert "https" not in clean
    assert "*" not in clean and "_" not in clean and "~" not in clean


def test_strip_markdown_unclosed_code_fence_is_omitted():
    clean = strip_markdown_for_speech("Look:\n```python\nprint('raw')\n")
    assert "Look:" in clean
    assert "(code omitted)" in clean
    assert "print" not in clean and "```" not in clean


def test_splitter_keeps_fenced_code_with_prose_intact():
    s = SentenceSplitter()
    md = (
        'Here is code:\n```python\nprint("First. Second")\n\nprint("x")\n```\n'
        "Done now. Next sentence."
    )
    out = s.feed(md)
    # Prose before the fence, the code block itself (spoken as "(code
    # omitted)") and the following sentence are emitted as separate pieces
    # as soon as each boundary is known, not held until the whole reply.
    assert out == [
        "Here is code:",
        '```python\nprint("First. Second")\n\nprint("x")\n```',
        "Done now.",
    ]
    assert "print" in out[1] and "(code omitted)" in strip_markdown_for_speech(out[1])
    assert s.flush() == "Next sentence."


def test_splitter_unclosed_fence_emits_preceding_prose():
    s = SentenceSplitter()
    md = "Here:\n```\nCode. More\n\nNext"
    assert s.feed(md) == ["Here:"]
    assert s.flush() == "```\nCode. More\n\nNext"


def test_strip_markdown_horizontal_rules():
    clean = strip_markdown_for_speech(
        "First.\n\n---\n\nSecond.\n***\nThird.\n- - -\nFourth.\n_ _ _\nFifth."
    )
    assert all(word in clean for word in ("First.", "Second.", "Third.", "Fourth.", "Fifth."))
    assert "---" not in clean and "***" not in clean
    assert "- -" not in clean and "_ _" not in clean


def test_splitter_ellipsis_and_quoted_sentence():
    s = SentenceSplitter()
    out = s.feed('Wait... "Really?" Yes! trailing')
    assert out == ["Wait...", '"Really?"', "Yes!"]
    assert s.flush() == "trailing"


def test_splitter_incremental_plain_prose():
    s = SentenceSplitter()
    chunks = ["First ", "sentence. ", "Second ", "with Dr. ", "Smith. ", "\n\nThird", " line"]
    emitted: list[str] = []
    for chunk in chunks:
        emitted.extend(s.feed(chunk))
    assert emitted == ["First sentence.", "Second with Dr. Smith."]
    assert s.flush() == "Third line"


def test_splitter_incremental_fenced_blocks():
    s = SentenceSplitter()
    # Backtick fence split across deltas
    assert s.feed("Intro:\n``") == []
    assert s.feed("`py\nprint('a. ") == ["Intro:"]
    assert s.feed("b')\n``") == []
    assert s.feed("`\n") == ["```py\nprint('a. b')\n```"]
    assert s.feed("After. ") == ["After."]
    assert s.flush() == ""

    # Tilde fence streamed incrementally
    s = SentenceSplitter()
    assert s.feed("Before\n~~") == []
    assert s.feed("~\ncode. line\n") == ["Before"]
    assert s.feed("~~~\nNext") == ["~~~\ncode. line\n~~~"]
    assert s.flush() == "Next"

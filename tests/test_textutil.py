from rag_eval_engine.textutil import (
    question_terms,
    split_question,
    split_sentences,
    terms,
    tokenize,
)


def test_other_alphabets_are_words_too() -> None:
    assert tokenize("Ключи API меняют") == ["ключи", "api", "меняют"]
    assert split_sentences("Ключи меняют раз в 90 дней. Старый ключ живёт сутки.") == [
        "Ключи меняют раз в 90 дней.",
        "Старый ключ живёт сутки.",
    ]


def test_a_sentence_may_start_with_code() -> None:
    text = "`/health` reports liveness. `/ready` reports readiness, e.g. the store."
    assert split_sentences(text) == [
        "`/health` reports liveness.",
        "`/ready` reports readiness, e.g. the store.",
    ]


def test_forms_of_a_word_are_one_term() -> None:
    assert terms("rotated") == terms("rotation") == terms("rotates")
    assert terms("queries") == terms("querys") == terms("query")
    assert terms("ключей") == terms("ключи")


def test_a_level_is_found_with_and_without_the_hyphen() -> None:
    assert set(terms("sev4")) <= set(terms("SEV-4"))
    assert not set(terms("sev4")) & set(terms("SEV-1"))


def test_question_words_and_pronouns_are_not_what_is_asked_about() -> None:
    assert question_terms("How often do we have to rotate our keys?") == terms("rotate keys")
    assert question_terms("How long do you keep my logs?") == terms("keep logs")
    # Without "how" the same word carries meaning.
    assert "long" in question_terms("long jobs")


def test_double_questions_are_split_and_others_are_not() -> None:
    assert split_question("How long is X, and when does Y end?") == [
        "How long is X",
        "when does Y end?",
    ]
    assert split_question("Who pays, and for how long?") == ["Who pays", "for how long?"]
    assert split_question("How long is X? When does Y end?") == [
        "How long is X?",
        "When does Y end?",
    ]
    assert split_question("What are the size and overlap?") == ["What are the size and overlap?"]
    assert split_question("I lost my key. What now?") == ["I lost my key. What now?"]


def test_a_part_that_says_it_keeps_the_part_that_says_what() -> None:
    assert split_question("How big is a backup, and how often is it taken?") == [
        "How big is a backup",
        "How big is a backup, and how often is it taken?",
    ]

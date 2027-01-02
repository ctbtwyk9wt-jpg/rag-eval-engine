"""What the default mode must get right: each test is a way in which it used to answer wrongly.

The documents are invented here, so that the rules are not tested on the texts they were tuned on.
"""

from collections import Counter

import pytest

from rag_eval_engine.engine import Engine
from rag_eval_engine.generation.answer_type import holds_value, wanted_value
from rag_eval_engine.settings import Settings
from rag_eval_engine.textutil import fix_typos, tokenize

DOCS = {
    "visas.md": """# Visitor badges

A visitor badge is valid for 3 days. Badges are printed at the front desk.

## Lost badges

A lost badge costs $15 to replace.""",
    "visas-2019.md": """# Visitor badges (2019 rules)

Status: superseded by the current rules.

A visitor badge was valid for 10 days. Guests were met by the night porter.""",
    "visas-lab.md": """# Visitor badges for the Harwell laboratory

A visitor badge is valid for 1 day in the laboratory. Dosimeters are mandatory.""",
    "parking.md": """# Parking

The garage opens at 06:30 and has 240 spaces. Electric cars may charge for free.""",
    "canteen-ru.md": """# Столовая

Столовая работает с 12:00 до 15:00. Обед для сотрудников стоит 250 рублей.""",
}


@pytest.fixture
async def engine() -> Engine:
    engine = Engine(Settings(auto_ingest_sample_docs=False))
    await engine.start()
    for source, content in DOCS.items():
        await engine.ingestion.ingest_payload(
            source=source, content=content, media_type="text/markdown"
        )
    yield engine
    await engine.stop()


async def test_a_superseded_document_does_not_answer_for_today(engine: Engine) -> None:
    now = await engine.query("How long is a visitor badge valid?", k=5)
    assert "3 days" in now.answer and "10 days" not in now.answer
    assert "visas-2019.md" not in {chunk.source for chunk in now.retrieved}


@pytest.mark.parametrize(
    "question",
    [
        "How long was a visitor badge valid under the old rules?",
        "How long is a visitor badge valid by the 2019 rules?",
    ],
)
async def test_a_superseded_document_answers_for_the_past(engine: Engine, question: str) -> None:
    then = await engine.query(question, k=5)
    assert "10 days" in then.answer


async def test_now_and_then_can_be_asked_together(engine: Engine) -> None:
    both = await engine.query(
        "How long is a visitor badge valid now, and how long was it under the 2019 rules?", k=5
    )
    assert "3 days" in both.answer and "10 days" in both.answer


async def test_a_special_case_answers_only_when_it_is_named(engine: Engine) -> None:
    general = await engine.query("How long is a visitor badge valid?", k=5)
    assert "1 day " not in general.answer
    special = await engine.query("How long is a visitor badge valid in the laboratory?", k=5)
    assert "1 day " in special.answer


async def test_both_halves_of_a_question_are_answered(engine: Engine) -> None:
    both = await engine.query(
        "What does a lost badge cost to replace, and how many spaces does the garage have?", k=5
    )
    assert "$15" in both.answer and "240 spaces" in both.answer
    assert not both.refused


async def test_shared_words_without_the_value_are_not_an_answer(engine: Engine) -> None:
    result = await engine.query("How long does it take to print a badge at the front desk?", k=5)
    assert result.refused


async def test_russian_documents_answer_russian_questions(engine: Engine) -> None:
    result = await engine.query("Сколько стоит обед для сотрудников?", k=5)
    assert "250 рублей" in result.answer
    assert not result.refused


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("How much does a lost badge cost?", "money"),
        ("How often are keys rotated?", "time"),
        ("Which days are deploys allowed?", "day"),
        ("What caused the outage?", "cause"),
        ("How many roles are there?", "number"),
        ("Who approves a deploy?", None),
    ],
)
def test_the_kind_of_value_asked_for(question: str, kind: str | None) -> None:
    assert wanted_value(question) == kind


def test_a_code_is_not_an_amount() -> None:
    assert holds_value("There are four roles.", "number")
    assert not holds_value("SEV-1 requests return HTTP 401 and `error_2`.", "number")
    assert holds_value("Anything.", None)


def test_only_real_typos_are_fixed() -> None:
    vocabulary = Counter(tokenize("The container certificate and the pager take a place"))
    assert fix_typos("does conatiner need a certficate", vocabulary) == (
        "does container need a certificate"
    )
    assert fix_typos("War and peace on paper", vocabulary) == "War and peace on paper"

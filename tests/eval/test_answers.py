import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from app.agent import ask, open_agent
from app.evaluation.questions import (
    QUESTIONS,
    load_no_answer_questions,
    load_questions,
    pick,
)
from app.llm.config import Settings, get_settings
from app.llm.models import get_chat_model
from app.search.citations import CitedAnswer

pytestmark = pytest.mark.eval

SAMPLE = 10


@dataclass
class Answers:
    cited: dict[str, CitedAnswer] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


async def answer_all(settings: Settings, questions: Sequence[str]) -> Answers:
    model = get_chat_model(settings, settings.llm_provider, settings.llm_model)
    answers = Answers()
    async with open_agent(model) as agent:
        for i, question in enumerate(questions):
            config = {"configurable": {"thread_id": f"eval-{i}"}}
            try:
                result = await ask(
                    agent, question, config, time_limit=settings.agent_timeout
                )
            except Exception as error:
                answers.errors[question] = f"{type(error).__name__}: {error}"
            else:
                answers.cited[question] = result.cited
    return answers


def test_answers_cite_only_what_search_found():
    settings = get_settings()
    with_pages = [q.question for q in pick(load_questions(QUESTIONS), SAMPLE)]
    no_answer = [q.question for q in load_no_answer_questions(QUESTIONS)]

    answers = asyncio.run(answer_all(settings, [*with_pages, *no_answer]))

    problems = [f"error: {q}\n  {error}" for q, error in answers.errors.items()]
    problems += [
        f"unsupported {', '.join(cited.unsupported)}: {q}\n  {cited.text}"
        for q, cited in answers.cited.items()
        if cited.unsupported
    ]
    if not any(q in answers.cited and answers.cited[q].sources for q in with_pages):
        problems.append("no answer to a question with reference pages cites a source")
    assert not problems, "\n".join([settings.llm_model, *problems])

import pytest

from app.llm.config import Settings, get_settings
from app.llm.models import get_chat_model, get_embeddings

pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def settings() -> Settings:
    settings = get_settings()
    if settings.llm_provider != "ollama":
        pytest.skip("LLM_PROVIDER is not ollama")
    return settings


def test_chat_answers(settings: Settings) -> None:
    model = get_chat_model(settings, settings.llm_provider, settings.llm_model)
    answer = model.invoke("Ответь одним словом: привет")
    assert answer.text.strip()


def test_embeddings_return_vectors(settings: Settings) -> None:
    embeddings = get_embeddings(settings)
    query = embeddings.embed_query("колёсная пара")
    [document] = embeddings.embed_documents(["колёсная пара"])
    assert len(query) == len(document) > 0

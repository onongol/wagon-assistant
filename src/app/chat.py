from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.config import get_settings
from app.llm import get_chat_model


def stream_answer(model: BaseChatModel, history: list[BaseMessage]) -> str:
    parts = []
    for chunk in model.stream(history):
        print(chunk.text, end="", flush=True)
        parts.append(chunk.text)
    print()
    return "".join(parts)


def run_chat(model: BaseChatModel) -> None:
    history: list[BaseMessage] = []
    while (text := input("\nВы: ").strip()) not in ("", "exit"):
        history.append(HumanMessage(text))
        print("Модель: ", end="", flush=True)
        history.append(AIMessage(stream_answer(model, history)))


def main() -> None:
    try:
        run_chat(get_chat_model(get_settings()))
    except EOFError, KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()

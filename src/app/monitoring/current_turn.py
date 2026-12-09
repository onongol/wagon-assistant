from collections.abc import Sequence

from langchain_core.messages import BaseMessage, HumanMessage


def current_turn(messages: Sequence[BaseMessage]) -> Sequence[BaseMessage]:
    start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    return messages[start + 1 :]

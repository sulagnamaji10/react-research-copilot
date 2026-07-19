from typing import TypedDict, List


class AgentState(TypedDict):
    question: str
    thoughts: List[str]
    actions: List[str]
    observations: List[str]
    answer: str
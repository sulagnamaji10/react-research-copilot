import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.pipeline import build_pipeline
from src.tools.search_tool import set_retriever
from src.agent.react_agent import ReactAgent

retriever = build_pipeline()

set_retriever(retriever)

agent = ReactAgent()

agent.run(
    "What is Retrieval-Augmented Generation?"
)
import argparse

from src.utils.pipeline import build_pipeline
from src.tools.search_tool import set_retriever
from src.agent.react_agent import ReactAgent


def main():
    parser = argparse.ArgumentParser(
        description="ReAct Research Copilot"
    )

    parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Question to ask the research copilot"
    )

    args = parser.parse_args()

    print("\nInitializing Research Copilot...")
    print("Loading documents...")
    print("Building retrieval pipeline...\n")

    retriever = build_pipeline()

    set_retriever(retriever)

    agent = ReactAgent()

    agent.run(args.question)


if __name__ == "__main__":
    main()
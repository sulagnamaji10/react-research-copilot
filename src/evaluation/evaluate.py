import json
from pathlib import Path


from src.utils.pipeline import build_pipeline
from src.tools.search_tool import set_retriever
from src.agent.react_agent import ReactAgent


def evaluate():

    questions = [
        "What is Retrieval-Augmented Generation?",
        "What are the stages of a RAG pipeline?",
        "Why are citations important in RAG?",
        "What is faithfulness in LLM evaluation?",
        "Why do ReAct agents use tools?"
    ]

    retriever = build_pipeline()

    set_retriever(retriever)

    agent = ReactAgent()

    results = []

    for i, question in enumerate(questions, start=1):

        print(f"\n{'='*70}")
        print(f"Question {i}: {question}")
        print(f"{'='*70}")

        answer = agent.run(question)

        results.append({
            "question": question,
            "answer": answer
        })

    output_path = Path("evaluation_results.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(f"\nEvaluation completed!")
    print(f"Results saved to: {output_path.resolve()}")


if __name__ == "__main__":
    evaluate()
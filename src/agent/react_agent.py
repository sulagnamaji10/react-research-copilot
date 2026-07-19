from src.llm.ollama_client import llm
from src.tools.search_tool import search
from src.tools.open_file_tool import open_file
from src.tools.read_chunk_tool import read_chunk


class ReactAgent:

    def __init__(self):

        self.tools = {
            "search": search,
            "open_file": open_file,
            "read_chunk": read_chunk
        }

        # Store the reasoning process
        self.reasoning_trace = []

    def think(self, question):

        prompt = f"""
You are an AI research assistant.

The user asked:

{question}

Available tools:

1. search(query)
2. open_file(filename)
3. read_chunk(chunk_id)

Choose the best tool.

Reply ONLY with one of:

search
open_file
read_chunk
"""

        response = llm.invoke(prompt)

        return response.content.strip().lower()

    def act(self, tool_name, question):

        if "search" in tool_name:
            return search.invoke({"query": question})

        elif "open_file" in tool_name:
            return "open_file tool is not implemented in this demo."

        elif "read_chunk" in tool_name:
            return "read_chunk tool is not implemented in this demo."

        return "No valid tool selected."

    def observe(self, question, observation):

        prompt = f"""
You are an expert research assistant.

Question:
{question}

Retrieved Context:
{observation}

Instructions:

1. Read ALL retrieved documents carefully.

2. Ignore documents that are unrelated to the user's question.

3. Use ONLY the documents that directly answer the question.

4. If multiple documents provide the same answer, combine them.

5. At the end, list the filename(s) used to answer the question.

6. Do NOT include information from irrelevant documents.

7. If the answer cannot be found in the retrieved context, say:
"I don't have enough information from the retrieved documents."

Answer:
"""

        response = llm.invoke(prompt)

        return response.content

    def run(self, question):

        # Clear previous reasoning
        self.reasoning_trace.clear()

        print("=" * 60)
        print("QUESTION")
        print("=" * 60)
        print(question)

        # ---------------- THOUGHT ----------------
        tool = self.think(question)

        self.reasoning_trace.append({
            "step": 1,
            "thought": f"Selected Tool: {tool}"
        })

        print("\n")
        print("=" * 60)
        print("THOUGHT")
        print("=" * 60)
        print(f"Selected Tool: {tool}")

        # ---------------- ACTION ----------------
        observation = self.act(tool, question)

        self.reasoning_trace.append({
            "step": 2,
            "action": tool,
            "observation": observation
        })

        print("\n")
        print("=" * 60)
        print("OBSERVATION")
        print("=" * 60)
        print(observation)

        # ---------------- FINAL ANSWER ----------------
        answer = self.observe(question, observation)

        self.reasoning_trace.append({
            "step": 3,
            "final_answer": answer
        })

        print("\n")
        print("=" * 60)
        print("FINAL ANSWER")
        print("=" * 60)
        print(answer)

        # ---------------- TRACE ----------------
        print("\n")
        print("=" * 60)
        print("REASONING TRACE")
        print("=" * 60)

        for step in self.reasoning_trace:
            print(step)

        return answer
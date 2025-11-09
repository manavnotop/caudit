import json
import time
from operator import add
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from tools import read_python_file

load_dotenv()


llm = ChatOpenAI(
    model="minimax/minimax-m2",
    base_url="https://openrouter.ai/api/v1",
)

tools = [read_python_file]


class ReviewState(TypedDict):
    messages: Annotated[list[BaseMessage], add]
    filename: str
    code: str
    bug_report: str
    refactor_report: str
    doc_report: str
    final_review: dict


BUG_AGENT_SYSTEM = (
    "You are BugAgent, an expert Python code reviewer. "
    "Analyze the given code and find logical errors, potential bugs, or risky patterns. "
    "Return a JSON with key 'potential_bugs' as a list of concise strings."
)

REFACTOR_AGENT_SYSTEM = (
    "You are RefactorAgent, a senior software engineer who suggests improvements. "
    "Suggest optimizations, code simplifications, or Pythonic refactors. "
    "Return a JSON with key 'improvements' as a list of concise strings."
)

DOC_AGENT_SYSTEM = (
    "You are DocAgent, a readability and documentation reviewer. "
    "Summarize what the code does, rate its readability (0-10), and suggest documentation improvements. "
    "Return JSON with keys: 'summary', 'documentation_feedback' (list), and 'readability_score' (float)."
)

COORDINATOR_SYSTEM = (
    "You are a reviewer coordinator that merges all reports from BugAgent, RefactorAgent, and DocAgent. "
    "Combine them into one clean JSON with keys: summary, improvements, potential_bugs, documentation_feedback, readability_score."
)

bug_agent = create_agent(model=llm, tools=tools, state_schema=None)
refactor_agent = create_agent(model=llm, tools=tools, state_schema=None)
doc_agent = create_agent(model=llm, tools=tools, state_schema=None)
merge_agent = create_agent(model=llm, tools=tools, state_schema=None)


def read_file_node(state: ReviewState) -> ReviewState:
    """Reads the Python file locally using the read_python_file tool."""
    print("📂 [1/5] Reading file:", state["filename"])
    start_time = time.time()
    code_content = read_python_file.run(state["filename"])
    print(
        f"✅ File read successfully ({len(code_content)} chars, {time.time() - start_time:.2f}s)"
    )
    return {**state, "code": code_content, "message": []}


def bug_agent_node(state: ReviewState) -> ReviewState:
    print("🐞 [2/5] Running BugAgent analysis...")
    start_time = time.time()
    prompt = f"Analyze this Python code and return a JSON with key 'potential_bugs'.\n\n{state['code']}"
    result = bug_agent.invoke(
        {
            "messages": [
                SystemMessage(content=BUG_AGENT_SYSTEM),
                HumanMessage(content=prompt),
            ]
        }
    )
    bug_report = extract_json_content(result)
    print(f"✅ BugAgent completed in {time.time() - start_time:.2f}s")
    return {**state, "bug_report": bug_report, "messages": result["messages"]}


def refactor_agent_node(state: ReviewState) -> ReviewState:
    print("🛠️ [3/5] Running RefactorAgent suggestions...")
    start_time = time.time()
    prompt = f"Suggest improvements for this Python code and return a JSON with key 'improvements'.\n\n{state['code']}"
    result = refactor_agent.invoke(
        {
            "messages": [
                SystemMessage(content=REFACTOR_AGENT_SYSTEM),
                HumanMessage(content=prompt),
            ]
        }
    )
    refactor_report = extract_json_content(result)
    print(f"✅ RefactorAgent completed in {time.time() - start_time:.2f}s")
    return {**state, "refactor_report": refactor_report, "messages": result["messages"]}


def doc_agent_node(state: ReviewState) -> ReviewState:
    print("📘 [4/5] Running DocAgent analysis...")
    start_time = time.time()
    prompt = (
        f"Analyze the documentation and readability for this code:\n\n{state['code']}"
    )
    result = doc_agent.invoke(
        {
            "messages": [
                SystemMessage(content=DOC_AGENT_SYSTEM),
                HumanMessage(content=prompt),
            ]
        }
    )
    doc_report = extract_json_content(result)
    print(f"✅ DocAgent completed in {time.time() - start_time:.2f}s")
    return {**state, "doc_report": doc_report, "messages": result["messages"]}


def merge_node(state: ReviewState) -> ReviewState:
    print("🔄 [5/5] Merging all reports into final summary...")
    start_time = time.time()
    """Combines reports into one unified review summary."""
    combined_input = json.dumps(
        {
            "bug_report": state.get("bug_report"),
            "refactor_report": state.get("refactor_report"),
            "doc_report": state.get("doc_report"),
        },
        indent=2,
    )

    result = merge_agent.invoke(
        {
            "messages": [
                SystemMessage(content=COORDINATOR_SYSTEM),
                HumanMessage(content=combined_input),
            ]
        }
    )
    print(f"✅ Merge completed in {time.time() - start_time:.2f}s")
    review_summary = extract_json_content(result)
    print("🎉 Review process finished successfully!")
    return {**state, "review_summary": review_summary, "messages": result["messages"]}


def extract_json_content(result) -> str:
    """Extracts JSON content from an LLM response."""
    for msg in result["messages"]:
        if hasattr(msg, "content") and isinstance(msg.content, str):
            content = msg.content.strip()
            try:
                json.loads(content)
                return content
            except json.JSONDecodeError:
                continue
    return "{}"


def build_graph():
    graph = StateGraph(ReviewState)

    graph.add_node("read_file", read_file_node)
    graph.add_node("bug_agent", bug_agent_node)
    graph.add_node("refactor_agent", refactor_agent_node)
    graph.add_node("doc_agent", doc_agent_node)
    graph.add_node("merge", merge_node)

    graph.add_edge(START, "read_file")

    # parallel after reading file
    graph.add_edge("read_file", "bug_agent")
    graph.add_edge("read_file", "refactor_agent")
    graph.add_edge("read_file", "doc_agent")

    # merge results
    graph.add_edge("bug_agent", "merge")
    graph.add_edge("refactor_agent", "merge")
    graph.add_edge("doc_agent", "merge")

    graph.add_edge("merge", END)

    return graph.compile()

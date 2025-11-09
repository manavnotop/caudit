import time
from operator import add
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from tools import read_python_file

load_dotenv()

llm = ChatOpenAI(
    model="moonshotai/kimi-k2-thinking",
    base_url="https://openrouter.ai/api/v1",
)


class BugReport(BaseModel):
    potential_bugs: List[str] = Field(description="List of potential bugs found")


class RefactorReport(BaseModel):
    improvements: List[str] = Field(description="List of improvement suggestions")


class DocReport(BaseModel):
    summary: str = Field(description="Summary of what the code does")
    documentation_feedback: List[str] = Field(
        description="Documentation improvement suggestions"
    )
    readability_score: float = Field(description="Readability score from 0-10")


class FinalReview(BaseModel):
    summary: str = Field(description="Overall summary of the code")
    improvements: List[str] = Field(description="All improvement suggestions")
    potential_bugs: List[str] = Field(description="All potential bugs found")
    documentation_feedback: List[str] = Field(description="All documentation feedback")
    readability_score: float = Field(description="Overall readability score")


class ReviewState(TypedDict):
    messages: Annotated[list[BaseMessage], add]
    filename: str
    code: str
    bug_report: BugReport
    refactor_report: RefactorReport
    doc_report: DocReport
    final_review: FinalReview


bug_agent = llm.with_structured_output(BugReport)
refactor_agent = llm.with_structured_output(RefactorReport)
doc_agent = llm.with_structured_output(DocReport)
merge_agent = llm.with_structured_output(FinalReview)


BUG_AGENT_PROMPT = """You are BugAgent, an expert Python code reviewer.
Analyze the given code and find logical errors, potential bugs, or risky patterns.
Identify issues like: incorrect logic, edge cases not handled, resource leaks, type errors, etc.

Code to analyze:
{code}"""

REFACTOR_AGENT_PROMPT = """You are RefactorAgent, a senior software engineer who suggests improvements.
Suggest optimizations, code simplifications, or Pythonic refactors.
Focus on: performance improvements, code clarity, better patterns, removing duplication, etc.

Code to analyze:
{code}"""

DOC_AGENT_PROMPT = """You are DocAgent, a readability and documentation reviewer.
Analyze the code and provide:
1. A summary of what the code does
2. Documentation improvement suggestions (docstrings, comments, type hints)
3. A readability score from 0-10

Code to analyze:
{code}"""

COORDINATOR_PROMPT = """You are a reviewer coordinator that merges all reports from BugAgent, RefactorAgent, and DocAgent.
Combine the following reports into one comprehensive review:

Bug Report:
{bug_report}

Refactor Report:
{refactor_report}

Documentation Report:
{doc_report}

Create a unified review that:
- Uses the documentation summary as the base summary
- Combines all improvements from RefactorAgent
- Includes all bugs from BugAgent
- Includes all documentation feedback from DocAgent
- Uses the readability score from DocAgent"""


def read_file_node(state: ReviewState) -> ReviewState:
    """Reads the Python file locally using the read_python_file tool."""
    print("📂 [1/5] Reading file:", state["filename"])
    start_time = time.time()
    code_content = read_python_file.run(state["filename"])
    print(
        f"✅ File read successfully ({len(code_content)} chars, {time.time() - start_time:.2f}s)"
    )
    return {**state, "code": code_content, "messages": []}


def bug_agent_node(state: ReviewState) -> ReviewState:
    """Analyzes code for potential bugs."""
    print("🐞 [2/5] Running BugAgent analysis...")
    start_time = time.time()

    prompt = BUG_AGENT_PROMPT.format(code=state["code"])
    bug_report = bug_agent.invoke(prompt)

    print(f"✅ BugAgent completed in {time.time() - start_time:.2f}s")
    print(f"   Found {len(bug_report.potential_bugs)} potential bugs")
    return {"bug_report": bug_report}


def refactor_agent_node(state: ReviewState) -> ReviewState:
    """Suggests code improvements and refactoring opportunities."""
    print("🛠️ [3/5] Running RefactorAgent suggestions...")
    start_time = time.time()

    prompt = REFACTOR_AGENT_PROMPT.format(code=state["code"])
    refactor_report = refactor_agent.invoke(prompt)

    print(f"✅ RefactorAgent completed in {time.time() - start_time:.2f}s")
    print(f"   Suggested {len(refactor_report.improvements)} improvements")
    return {"refactor_report": refactor_report}


def doc_agent_node(state: ReviewState) -> ReviewState:
    """Analyzes documentation and readability."""
    print("📘 [4/5] Running DocAgent analysis...")
    start_time = time.time()

    prompt = DOC_AGENT_PROMPT.format(code=state["code"])
    doc_report = doc_agent.invoke(prompt)

    print(f"✅ DocAgent completed in {time.time() - start_time:.2f}s")
    print(f"   Readability score: {doc_report.readability_score}/10")
    return {"doc_report": doc_report}


def merge_node(state: ReviewState) -> ReviewState:
    """Combines all reports into one unified review summary."""
    print("🔄 [5/5] Merging all reports into final summary...")
    start_time = time.time()

    prompt = COORDINATOR_PROMPT.format(
        bug_report=state["bug_report"].model_dump_json(indent=2),
        refactor_report=state["refactor_report"].model_dump_json(indent=2),
        doc_report=state["doc_report"].model_dump_json(indent=2),
    )

    final_review = merge_agent.invoke(prompt)

    print(f"✅ Merge completed in {time.time() - start_time:.2f}s")
    print("🎉 Review process finished successfully!")
    return {"final_review": final_review}


def build_graph():
    """Builds and compiles the review workflow graph."""
    graph = StateGraph(ReviewState)

    # Add nodes
    graph.add_node("read_file", read_file_node)
    graph.add_node("bug_agent", bug_agent_node)
    graph.add_node("refactor_agent", refactor_agent_node)
    graph.add_node("doc_agent", doc_agent_node)
    graph.add_node("merge", merge_node)

    # Define flow
    graph.add_edge(START, "read_file")

    # Parallel execution after reading file
    graph.add_edge("read_file", "bug_agent")
    graph.add_edge("read_file", "refactor_agent")
    graph.add_edge("read_file", "doc_agent")

    # Merge results
    graph.add_edge("bug_agent", "merge")
    graph.add_edge("refactor_agent", "merge")
    graph.add_edge("doc_agent", "merge")

    graph.add_edge("merge", END)

    return graph.compile()

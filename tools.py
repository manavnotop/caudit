import os

from langchain.tools import tool


@tool
def read_python_file(filename: str) -> str:
    """Reads a Python file and returns its contents."""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"filename {filename} ", "not found")
    with open(filename, "r") as f:
        return f.read()

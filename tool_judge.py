import os
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

API_KEY = os.getenv("ONLINECOMP", "")

def code_execute(
    source_code: str,
    language_id: int = 71,  # 71 is Python 3
    stdin: str = "",
    expected_output: str = None,
    api_key: str = API_KEY,
    base_url: str = "https://api.onlinecompiler.io/api/judge0"
) -> dict:
    """
    Executes source code via a Judge0-compatible API and returns a clean result dictionary.
    """
    endpoint = f"{base_url}/submissions?wait=true"
    
    headers = {
        "Content-Type": "application/json",
        "X-Auth-Token": api_key
    }
    
    payload = {
        "language_id": language_id,
        "source_code": source_code,
        "stdin": stdin
    }
    
    if expected_output is not None:
        payload["expected_output"] = expected_output

    try:
        response = requests.post(endpoint, json=payload, headers=headers, timeout=35)
        response.raise_for_status()
        data = response.json()
        
        return {
            "status": data.get("status", {}).get("description"),
            "stdout": data.get("stdout"),
            "stderr": data.get("stderr"),
            "compile_output": data.get("compile_output"),
            "time": data.get("time"),
            "memory": data.get("memory"),
            "raw": data  # Keep full response just in case
        }
        
    except requests.exceptions.RequestException as e:
        return {
            "status": "API Request Error",
            "error": str(e)
        }

@tool(parse_docstring=True)
def execute_code(
    source_code: str,
    language_id: int = 71,
    stdin: str = "",
    expected_output: str | None = None,
) -> dict:
    """Run source code in a remote sandbox and return its result.

    Use this to check whether code compiles, what it prints for a given
    input, or whether its output matches an expected answer.

    Args:
        source_code: Full program source code.
        language_id: Judge0 language id. 50=C, 54=C++, 62=Java,
            63=JavaScript, 71=Python, 60=Go, 73=Rust.
        stdin: Text fed to the program's standard input.
        expected_output: If given, the status is "Accepted" only when stdout
            matches it, otherwise "Wrong Answer".

    Returns:
        Dict with status, stdout, stderr, compile_output, time and memory.
    """
    result = code_execute(
        source_code=source_code,
        language_id=language_id,
        stdin=stdin,
        expected_output=expected_output,
    )
    result.pop("raw", None)  # keep the model's context small
    return result


# --- Example Usage ---
if __name__ == "__main__":
    sample_code = """
a, b = map(int, input().split())
print(a + b)
"""
    result = code_execute(
        source_code=sample_code,
        language_id=71,
        stdin="10 25",
        expected_output="35"
    )
    
    print("Status:", result["status"])   # Output: Accepted
    print("Output:", result["stdout"])   # Output: 35\n
    print("Time:", result["time"], "s")
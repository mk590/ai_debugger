import time
import os
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

API_KEY = os.getenv("ONLINECOMP", "")
BASE_URL = "https://api.onlinecompiler.io/api/judge0"

LANGUAGE_IDS = {
    "c": 50,
    "cpp": 54,
    "java": 62,
    "javascript": 63,
    "python": 71,
    "go": 60,
    "rust": 73,
}

def _get_lang_id(language: str | int) -> int:
    if isinstance(language, int):
        return language
    lang_id = LANGUAGE_IDS.get(language.lower())
    if not lang_id:
        raise ValueError(f"Unsupported language: {language}")
    return lang_id


def _run_judge0(
    source_code: str,
    stdins: list[str],
    language: str | int,
    api_key: str = API_KEY,
    base_url: str = BASE_URL,
    poll_interval: float = 1.0
) -> list[dict]:
    """
    Core Judge0 runner:
    - Uses single endpoint (/submissions?wait=true) if len(stdins) == 1
    - Uses batch endpoint (/submissions/batch) if len(stdins) > 1
    """
    if not stdins:
        return []
    if len(stdins) > 20:
        raise ValueError("OnlineCompiler allows max 20 submissions per batch.")

    lang_id = _get_lang_id(language)
    headers = {"Content-Type": "application/json", "X-Auth-Token": api_key}

    # --- CASE 1: SINGLE CALL (batch_size == 1) ---
    if len(stdins) == 1:
        payload = {
            "language_id": lang_id,
            "source_code": source_code,
            "stdin": stdins[0],
        }
        res = requests.post(
            f"{base_url}/submissions?wait=true",
            json=payload,
            headers=headers,
            timeout=35
        )
        res.raise_for_status()
        return [res.json()]

    # --- CASE 2: BATCH CALL (batch_size > 1) ---
    submissions = [
        {
            "language_id": lang_id,
            "source_code": source_code,
            "stdin": s,
        }
        for s in stdins
    ]

    post_res = requests.post(
        f"{base_url}/submissions/batch",
        json={"submissions": submissions},
        headers=headers,
        timeout=35
    )
    post_res.raise_for_status()
    tokens = ",".join(item["token"] for item in post_res.json())

    # Poll until all batch items finish (status id > 2)
    while True:
        get_res = requests.get(
            f"{base_url}/submissions/batch",
            params={"tokens": tokens},
            headers=headers,
            timeout=35
        )
        get_res.raise_for_status()
        results = get_res.json().get("submissions", [])

        if all(sub.get("status", {}).get("id", 0) > 2 for sub in results):
            return results
        time.sleep(poll_interval)


def verify_testcases(
    inputs: list[str],
    solution_code: str,
    language: str | int = "python",
    validator_code: str = "",
    api_key: str = API_KEY,
    base_url: str = BASE_URL,
) -> dict:
    """
    Verifies LLM-written test inputs and produces their expected outputs.
    1. If validator_code is given, runs it on each input in the sandbox;
       inputs it rejects go to "rejected".
    2. Runs solution_code (the brute-force solution) on the remaining inputs;
       its stdout becomes expected_output.
    """
    verified = []
    rejected = []

    if validator_code:
        val_results = _run_judge0(
            source_code=validator_code,
            stdins=inputs,
            language=language,
            api_key=api_key,
            base_url=base_url,
        )
        valid_inputs = []
        for stdin, res in zip(inputs, val_results):
            # Status ID 3 = Accepted (exit code 0)
            if res.get("status", {}).get("id") == 3:
                valid_inputs.append(stdin)
            else:
                rejected.append({
                    "stdin": stdin,
                    "status": res.get("status", {}).get("description"),
                    "error": res.get("stderr") or res.get("compile_output"),
                })
    else:
        valid_inputs = list(inputs)

    if valid_inputs:
        sol_results = _run_judge0(
            source_code=solution_code,
            stdins=valid_inputs,
            language=language,
            api_key=api_key,
            base_url=base_url,
        )
        for stdin, res in zip(valid_inputs, sol_results):
            if res.get("status", {}).get("id") == 3:
                verified.append({
                    "stdin": stdin,
                    "expected_output": res.get("stdout") or "",
                })
            else:
                rejected.append({
                    "stdin": stdin,
                    "status": f"Reference Solution Failed ({res.get('status', {}).get('description')})",
                    "error": res.get("stderr") or res.get("compile_output"),
                })

    return {"verified": verified, "rejected": rejected}


@tool(parse_docstring=True)
def generate_testcases(
    inputs: list[str],
    solution_code: str,
    language: str = "python",
    validator_code: str = "",
) -> dict:
    """Verify candidate test inputs and compute their expected outputs.

    Runs the brute-force solution in the sandbox on each input. Each input
    that runs successfully becomes a test case whose expected_output is the
    solution's stdout. Inputs that fail are returned as rejected.

    Args:
        inputs: Candidate stdin strings you wrote, 1 to 20 items. Include
            edge cases (minimum and maximum values, smallest sizes, duplicates)
            as well as typical cases.
        solution_code: Brute-force solution that reads stdin and prints the
            answer. Its output is used as the expected output.
        language: Language of the solution and validator: c, cpp, java,
            javascript, python, go or rust.
        validator_code: Optional program that reads an input from stdin and
            exits non-zero (e.g. failed assert) if it breaks the constraints.
            Leave empty to skip validation.

    Returns:
        Dict with "verified" (list of {stdin, expected_output}) and
        "rejected" (list of {stdin, status, error}).
    """
    if not 1 <= len(inputs) <= 20:
        return {"verified": [], "rejected": [], "error": "inputs must contain 1 to 20 items"}
    try:
        return verify_testcases(
            inputs=inputs,
            solution_code=solution_code,
            language=language,
            validator_code=validator_code,
        )
    except (requests.RequestException, ValueError) as e:
        return {"verified": [], "rejected": [], "error": str(e)}


# ==========================================
# EXAMPLE USAGE
# ==========================================
if __name__ == "__main__":
    # Problem: Given two integers A and B (1 <= A, B <= 100), print A + B.

    # Candidate inputs, as the LLM would write them (one includes an out-of-range value)
    CANDIDATE_INPUTS = ["1 1\n", "100 100\n", "50 7\n", "120 5\n"]

    # Validator Script (exits non-zero via assert if constraints break)
    VALIDATOR_PY = """
import sys

lines = sys.stdin.read().splitlines()
assert len(lines) == 1, "Expected exactly 1 line"
parts = lines[0].split()
assert len(parts) == 2, "Expected 2 integers"
a, b = map(int, parts)
assert 1 <= a <= 100 and 1 <= b <= 100, f"Out of bounds: {a}, {b}"
"""

    # Brute-force solution
    SOLUTION_PY = """
a, b = map(int, input().split())
print(a + b)
"""

    out = verify_testcases(
        inputs=CANDIDATE_INPUTS,
        solution_code=SOLUTION_PY,
        language="python",
        validator_code=VALIDATOR_PY,
    )
    print(f"Verified ({len(out['verified'])}):", out["verified"])
    print(f"Rejected ({len(out['rejected'])}):", out["rejected"])

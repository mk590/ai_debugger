import time
import random
import os
import requests
from dotenv import load_dotenv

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


def generate_verified_testcases(
    batch_size: int,
    generator_fn,
    validator_code: str,
    validator_lang: str | int,
    solution_code: str,
    solution_lang: str | int,
    api_key: str = API_KEY,
    base_url: str = BASE_URL
) -> dict:
    """
    Full Pipeline:
    1. Generates `batch_size` random inputs locally using `generator_fn()`.
    2. Validates inputs in sandbox against `validator_code` (omitting expected_output).
    3. Runs valid inputs against `solution_code` to generate official `expected_output`.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    # Step 0: Generate random raw inputs locally
    raw_inputs = [generator_fn() for _ in range(batch_size)]

    # Step 1: Validate inputs in sandbox
    val_results = _run_judge0(
        source_code=validator_code,
        stdins=raw_inputs,
        language=validator_lang,
        api_key=api_key,
        base_url=base_url
    )

    valid_inputs = []
    rejected_cases = []

    for idx, res in enumerate(val_results):
        # Status ID 3 = Accepted (Exit code 0)
        if res.get("status", {}).get("id") == 3:
            valid_inputs.append(raw_inputs[idx])
        else:
            rejected_cases.append({
                "stdin": raw_inputs[idx],
                "status": res.get("status", {}).get("description"),
                "error": res.get("stderr") or res.get("compile_output")
            })

    # Step 2: Generate expected_output ONLY for valid inputs
    verified_testcases = []
    if valid_inputs:
        sol_results = _run_judge0(
            source_code=solution_code,
            stdins=valid_inputs,
            language=solution_lang,
            api_key=api_key,
            base_url=base_url
        )

        for idx, res in enumerate(sol_results):
            if res.get("status", {}).get("id") == 3:
                verified_testcases.append({
                    "stdin": valid_inputs[idx],
                    "expected_output": res.get("stdout", "")
                })
            else:
                rejected_cases.append({
                    "stdin": valid_inputs[idx],
                    "status": f"Reference Solution Failed ({res.get('status', {}).get('description')})",
                    "error": res.get("stderr") or res.get("compile_output")
                })

    return {
        "verified": verified_testcases,
        "rejected": rejected_cases
    }


# ==========================================
# EXAMPLE USAGE
# ==========================================
if __name__ == "__main__":
    # Problem: Given two integers A and B (1 <= A, B <= 100), print A + B.

    # 1. Local Random Input Generator (intentionally generates an invalid case ~20% of the time)
    def random_input_generator():
        a = random.randint(1, 120)  # > 100 will fail validation!
        b = random.randint(1, 100)
        return f"{a} {b}\n"

    # 2. Validator Script (exits non-zero via assert/sys.exit if constraints break)
    VALIDATOR_PY = """
import sys

lines = sys.stdin.read().splitlines()
assert len(lines) == 1, "Expected exactly 1 line"
parts = lines[0].split()
assert len(parts) == 2, "Expected 2 integers"
a, b = map(int, parts)
assert 1 <= a <= 100 and 1 <= b <= 100, f"Out of bounds: {a}, {b}"
"""

    # 3. Trusted Reference Solution
    SOLUTION_PY = """
a, b = map(int, input().split())
print(a + b)
"""

    # Test with batch_size = 1 (Triggers Single API Call)
    print("=== Running with batch_size = 1 (Single Mode) ===")
    single_out = generate_verified_testcases(
        batch_size=1,
        generator_fn=random_input_generator,
        validator_code=VALIDATOR_PY,
        validator_lang="python",
        solution_code=SOLUTION_PY,
        solution_lang="python"
    )
    print("Verified:", single_out["verified"])
    print("Rejected:", single_out["rejected"])

    # Test with batch_size = 5 (Triggers Batch API Call)
    print("\n=== Running with batch_size = 5 (Batch Mode) ===")
    batch_out = generate_verified_testcases(
        batch_size=5,
        generator_fn=random_input_generator,
        validator_code=VALIDATOR_PY,
        validator_lang="python",
        solution_code=SOLUTION_PY,
        solution_lang="python"
    )
    print(f"Verified ({len(batch_out['verified'])}):", batch_out["verified"])
    print(f"Rejected ({len(batch_out['rejected'])}):", batch_out["rejected"])
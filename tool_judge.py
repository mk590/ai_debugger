import os
import requests
from dotenv import load_dotenv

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
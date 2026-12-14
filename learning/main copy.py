import json
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Literal, NotRequired, TypedDict

import mlflow
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from langchain_core.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES


mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment("ai-python-debugger")

mlflow.langchain.autolog(run_tracer_inline=True)

problem = """
Given n items and a capacity, print the maximum value that fits.
Each item may be selected at most once.
""".strip()

buggy_code = """
n, capacity = map(int, input().split())
items = [tuple(map(int, input().split())) for _ in range(n)]
dp = [0] * (capacity + 1)
for weight, value in items:
    for current in range(weight, capacity + 1):
        dp[current] = max(dp[current], dp[current - weight] + value)
print(dp[capacity])
""".strip()

test_cases = [
    {"name": "two different items", "stdin": "2 5\n2 4\n3 5\n", "expected": "9\n"},
    {"name": "one item cannot repeat", "stdin": "1 4\n2 3\n", "expected": "3\n"},
    {"name": "best pair", "stdin": "3 6\n2 4\n3 5\n4 7\n", "expected": "11\n"},
]

class TestCase(BaseModel):
    stdin: str = Field(description="Input fed to the program")
    expected_output: str = Field(description="Expected stdout")


class DebuggerState(BaseModel):
    diagnosis_messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    tc_messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)   
    repair_messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    problem_statement: str = Field(description="Problem statement",default="")
    code: str = Field(description="Current code under test",default="")
    sample_test_cases: list = Field(default_factory=list, description="Sample test cases from the problem")
    diagnosis: str = Field(default="", description="Diagnosis of the bug")
    diagnose_pass: bool = Field(default=False)
    diagnosis_feedback: str = Field(default="")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence in the diagnosis, 0 to 1")
    failing_test_cases: list[TestCase] = Field(default_factory=list, description="Test cases the code fails")
    generated_test_cases: list[TestCase] = Field(default_factory=list, description="Generated test cases")
    brute_force_solution: str = Field(default="", description="Brute force reference solution code")
    diagnosis_counter: int = Field(default=0, ge=0, le=5, description="Diagnosis attempts, max 5")
    corrected_code: str = Field(default="", description="New corrected code")
    corrected_code_feedback: str = Field(default="", description="New corrected code feedback")
    solution_judge: bool = Field(default=False, description="True if the corrected code passes the judge")
    previous_generated_solutions: list[str] = Field(default_factory=list, description="Earlier solutions, updated when the final solution fails")
    original_buggy_code: str = Field(default="",description="Initial buggy code")
    repair_counter: int = Field(default=0, ge=0, le=10, description="Repair attempts, max 10, updated by the repair node")


 
SYSTEM_PROMPT_DG = """
You decide whether a Python repair needs more execution evidence. When visible
tests exist and none have run, call run_knapsack_test with sample test cases available. Run
one untested testcase per call. If a test passes, run the next untested test.
Stop after a failing result strongly supports the code-level diagnosis. Do not
rerun the same testcase with unchanged code. Use at most two tool calls. If no
tests are available, reason from the problem and code.

When the evidence is sufficient, do not include the repair. Return a diagnosis for the buggy program. Base the diagnosis on the code and
observations. Confidence measures diagnostic confidence, not proof of correctness.
Never claim a test passed unless a tool observation says it passed.

""".strip()

SYSTEM_PROMPT_parsed="""
take out the confidence and the diagnosis in the parsed format
 """



from langchain.chat_models import init_chat_model

model=init_chat_model(
    "claude-haiku-5-5"
)

from tool_judge import execute_code
from tool_testcase import generate_testcases

class Diagnosis(BaseModel):
    confidence:float=Field(ge=0,le=1,description="it gives the confidence score")  
    diagnosis :str=Field(description="what was the wrong with the code")

tools=[execute_code,generate_testcases]
tools_by_name={tool.name:tool for tool in tools}
model_with_tools=model.bind_tools(tools)
model_parsed_output=model.with_structured_output(Diagnosis)
tool_verify=ToolNode(tools,messages_key="repair_messages")
diagnosis_tool_node = ToolNode(tools, messages_key="diagnosis_messages")
tc_tool_node = ToolNode(tools, messages_key="tc_messages")

problem_context= f"""
Problem:
{problem}

Buggy Python program:
{buggy_code}

Visible testcases:
{test_cases}
"""


def diagnose(state):
  
    msgs = [
    SystemMessage(content=SYSTEM_PROMPT_DG),
    HumanMessage(content=problem_context),
    *state.diagnosis_messages,
    ]

    if state.diagnosis_feedback and isinstance(msgs[-1], AIMessage):
        msgs.append(
            HumanMessage(
                content=(
                    f"Your previous diagnosis was rejected by the verifier.\n"
                    f"Verifier feedback: {state.diagnosis_feedback}\n"
                    f"Re-examine the code and test cases, run tools if needed, and provide a corrected diagnosis."
                )
            )
        )



    response = model_with_tools.invoke(msgs)

    updates = [response]
    if state.diagnosis_feedback and (not state.diagnosis_messages or isinstance(state.diagnosis_messages[-1], AIMessage)):
        updates.insert(0, msgs[-1])

    return {"diagnosis_messages": updates}

def parsedout(state:DebuggerState):
    final_analysis = state.diagnosis_messages[-1].text
    msgs = [
    SystemMessage(content=SYSTEM_PROMPT_parsed),
    HumanMessage(content=f"Extract the diagnosis and confidence from this analysis:\n\n{final_analysis}"),
]
    temp=model_parsed_output.invoke(msgs)
    return {
    "confidence": temp.confidence,
    "diagnosis": temp.diagnosis,
    "diagnosis_counter": state.diagnosis_counter + 1
    }
    




def edge1(state:DebuggerState):
    last_msg=state.diagnosis_messages[-1]

    if not last_msg.tool_calls:
        return "parsedout"

    return "diagnosis_tool_node"

class GeneratedTestCases(BaseModel):
    # failing_test_cases: list[TestCase] = Field(default_factory=list, description="Test cases the code fails")
    # generated_test_cases: list[TestCase] = Field(default_factory=list, description="Generated test cases")
    brute_force_solution: str = Field(default="", description="Brute force reference solution code")
    test_cases: list[TestCase] = Field(
        description="List of edge-case and boundary test cases"
    )

test_case_generation_system_prompt="""
you are a competitive programmer  ,
you write the brute force solution of the program which passes without thinking about the time complexity , focusing on generation of solution that gives correct answer
and after generation of solution 
you think about the edge cases that can arise in a problem and then 
generate the edge cases where a solution is more likely to fail 
you are not going to generated the expected output only teh test cases 
you make tool calls to validate the generated test cases and then get a expected outcome
by running brute_force_solution via execute_code on each stdin
 """

human_prompt=f""" 
for given problem {problem} generate brute force solution, test cases, and validate and get final test cases
"""
testcase_generator_llm = model.with_structured_output(GeneratedTestCases)

def tc_worker(state:DebuggerState):
     msgs=[    SystemMessage(content=test_case_generation_system_prompt),
        HumanMessage(content=human_prompt),
        *state.tc_messages]
     return {"tc_messages":[model_with_tools.invoke(msgs)]}


def tc_parser(state: DebuggerState) -> dict:
    final_tc_report = state.tc_messages[-1].text
    msgs=[    SystemMessage(content=test_case_generation_system_prompt),
    HumanMessage(content=f"Extract the brute force solution and verified test cases from this output:\n\n{final_tc_report}"),
    ]
    result: GeneratedTestCases = testcase_generator_llm.invoke(msgs)
    return {
        # "failing_test_cases": result.failing_test_cases,
        #     "generated_test_cases": result.generated_test_cases,
            "brute_force_solution": result.brute_force_solution,
            "test_cases":result.test_cases
    }

def tool_edge(state:DebuggerState):
    last_message=state.tc_messages[-1]
    if not last_message.tool_calls:
        return "tc_parser"
    return "tc_tool_node"







class DiagnosisVerification(BaseModel):
    is_valid: bool = Field(description="True if the diagnosis accurately explains why the code fails")
    feedback: str = Field(description="If False, explain what is wrong or missing in the diagnosis; empty if True")

def verify_diagnosis(state:DebuggerState):
    msgs=[SystemMessage(content="You are a verifier, verify the diagnosis with the help of the test_cases , do not give the solution , just check if the diagnosis is correct or not "),HumanMessage(content=f"verify {state.diagnosis} for the {state.problem_statement} and {state.code} on the basis of the {state.sample_test_cases} & {state.generated_test_cases}, whether correct or not and give the reason behind this")]
    ans:DiagnosisVerification=model.with_structured_output(DiagnosisVerification).invoke(msgs)
    return {
        "diagnose_pass":ans.is_valid,
        "diagnosis_feedback":ans.feedback
    }

def verify_edge(state:DebuggerState):
    if state.diagnosis_counter >= 5:
        return END
    if state.diagnose_pass is False:
        return "diagnose"
    return "repair_node"





class RepairOutput(BaseModel):
    code: str = Field(description="Complete, corrected, and optimal Python solution code")


class RepairVerify(BaseModel):
    is_correct: bool = Field(default=False, description="True if the repaired code passes all test cases and matches brute force")
    feedback: str = Field(default="", description="Detailed explanation of any failing test cases or bugs; empty if True")


repair_llm = model.with_structured_output(RepairOutput)
verify_repair_llm = model.with_structured_output(RepairVerify)
repair_tool_node = ToolNode(tools, messages_key="repair_messages")


REPAIR_SYSTEM_PROMPT = """
You are an expert competitive programmer.
Given a problem statement, buggy code, its verified diagnosis, test cases, and a brute-force reference solution,
generate a clean, correct, and optimal Python solution.
"""

VERIFY_REPAIR_SYSTEM_PROMPT = """
You are a strict code verifier.
Given a problem statement, test cases, a brute-force reference solution, and a candidate repaired solution,
you MUST execute the candidate code against the test cases using your tools and compare its output with the expected outputs / brute-force solution.
Do not rely on static reading alone—always run the code via tools before giving your final assessment.
"""











def repair_node(state: DebuggerState) -> dict:
    prompt = (
        f"Problem Statement:\n{state.problem_statement}\n\n"
        f"Original Buggy Code:\n{state.original_buggy_code}\n\n"
        f"Verified Diagnosis:\n{state.diagnosis}\n\n"
        f"Brute Force Solution:\n{state.brute_force_solution}\n\n"
        f"Verified Test Cases:\n{[tc.model_dump() for tc in state.generated_test_cases]}\n"
    )

    previous_solutions = list(state.previous_generated_solutions)

    if state.repair_counter > 0 and not state.solution_judge:
        if state.corrected_code:
            previous_solutions.append(state.corrected_code)
        prompt += (
            f"\n--- PREVIOUS REPAIR ATTEMPT FAILED ---\n"
            f"Previous Attempted Code:\n{state.corrected_code}\n\n"
            f"Verifier Feedback:\n{state.corrected_code_feedback}\n\n"
            f"Fix the issues identified above and provide a corrected, optimal solution."
        )

    msgs = [
        SystemMessage(content=REPAIR_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]
    result: RepairOutput = repair_llm.invoke(msgs)

    candidate_msg = HumanMessage(
        content=(
            f"Candidate Repaired Solution (Attempt {state.repair_counter + 1}):\n"
            f"{result.code}\n\n"
            f"Run this candidate solution on all test cases using your tools and report whether every test passes."
        )
    )

    return {
        "corrected_code": result.code,
        "repair_counter": state.repair_counter + 1,
        "previous_generated_solutions": previous_solutions,
        "repair_messages": [candidate_msg],
    }


def verify_repair_worker(state: DebuggerState) -> dict:
    test_cases_str = str([tc.model_dump() for tc in state.generated_test_cases])
    static_context = (
        f"Problem Statement:\n{state.problem_statement}\n\n"
        f"Verified Test Cases:\n{test_cases_str}\n\n"
        f"Brute Force Solution:\n{state.brute_force_solution}\n"
    )

    msgs = [
        SystemMessage(content=VERIFY_REPAIR_SYSTEM_PROMPT),
        HumanMessage(content=static_context),
        *state.repair_messages,
    ]
    return {"repair_messages": [model_with_tools.invoke(msgs)]}


def verify_repair_pc(state: DebuggerState) -> dict:
    last_msg_text = state.repair_messages[-1].text

    msgs = [
        SystemMessage(content="Extract the final verification verdict and feedback from the verifier's report."),
        HumanMessage(content=f"Verifier Report:\n{last_msg_text}\n\nExtract is_correct and feedback."),
    ]
    res: RepairVerify = verify_repair_llm.invoke(msgs)

    return {
        "solution_judge": res.is_correct,
        "corrected_code_feedback": res.feedback,
    }


def verify_repair_tool_edge(state: DebuggerState) -> str:
    last_message = state.repair_messages[-1]
    if not last_message.tool_calls:
        return "verify_repair_pc"
    return "repair_tool_node"


def verify_repair_edge(state: DebuggerState) -> str:
    if state.solution_judge:
        return END
    if state.repair_counter >= 5:
        return END
    return "repair_node"


builder = StateGraph(DebuggerState)
builder.add_node("diagnose", diagnose)
builder.add_node("parsedout",parsedout)
builder.add_node("diagnosis_tool_node",diagnosis_tool_node)
builder.add_node("tc_worker",tc_worker)
builder.add_node("tc_tool_node",tc_tool_node)
builder.add_node("tc_parser",tc_parser)
builder.add_node("verify_diagnosis",verify_diagnosis)
builder.add_node("repair_node", repair_node)
builder.add_node("verify_repair_worker", verify_repair_worker)
builder.add_node("repair_tool_node", repair_tool_node)
builder.add_node("verify_repair_pc", verify_repair_pc)

# builder.add_edge(START,"diagnose")
# builder.add_conditional_edges("diagnose",edge1)
# builder.add_edge("diagnosis_tool_node", "diagnose")
# builder.add_edge("parsedout", "verify_diagnosis")

# builder.add_edge(START,"tc_worker")
# builder.add_conditional_edges("tc_worker",tool_edge)
# builder.add_edge("tc_tool_node","tc_worker")
# builder.add_edge("tc_parser","verify_diagnosis")
# builder.add_conditional_edges("verify_diagnosis",verify_edge)


# builder.add_edge("repair_node", "verify_repair_worker")
# builder.add_conditional_edges("verify_repair_worker", verify_repair_tool_edge)
# builder.add_edge("repair_tool_node", "verify_repair_worker")
# builder.add_conditional_edges("verify_repair_pc", verify_repair_edge)  

# builder.add_edge(START,"diagnose")
builder.add_conditional_edges("diagnose",edge1)
builder.add_edge("diagnosis_tool_node", "diagnose")
builder.add_edge("parsedout", "verify_diagnosis")

builder.add_edge(START,"tc_worker")
builder.add_conditional_edges("tc_worker",tool_edge)
builder.add_edge("tc_tool_node","tc_worker")
builder.add_edge("tc_parser","diagnose")
builder.add_conditional_edges("verify_diagnosis",verify_edge)


builder.add_edge("repair_node", "verify_repair_worker")
builder.add_conditional_edges("verify_repair_worker", verify_repair_tool_edge)
builder.add_edge("repair_tool_node", "verify_repair_worker")
builder.add_conditional_edges("verify_repair_pc", verify_repair_edge)  


graph = builder.compile()
result = graph.invoke({
    "problem_statement":problem,
    "code": buggy_code,
    "original_buggy_code": buggy_code,
    "sample_test_cases": test_cases,
})

print(result)

















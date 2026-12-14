from typing import Annotated

import mlflow
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from tool_judge import execute_code
from tool_testcase import LANGUAGE_IDS, generate_testcases


# ==============================================================================
# 0. SETUP (MLflow tracing, problem data, model, tools)
# ==============================================================================

try:
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("ai-code-debugger")
    mlflow.langchain.autolog(run_tracer_inline=True)
except Exception as exc:
    print(f"MLflow tracing disabled: {exc}")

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

model = init_chat_model("claude-haiku-5-5")

tools = [execute_code, generate_testcases]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)


# ==============================================================================
# 1. SCHEMAS (Parent State + Private Subgraph States)
# ==============================================================================

class TestCase(BaseModel):
    stdin: str = Field(description="Input fed to the program")
    expected_output: str = Field(description="Expected stdout")


class Diagnosis(BaseModel):
    confidence: float = Field(ge=0, le=1, description="it gives the confidence score")
    diagnosis: str = Field(description="what was the wrong with the code")


class DebuggerState(BaseModel):
    raw_input:str=Field(default="")
    language: str = Field(default="python", description="Language the code is written in, set by parse")
    # Shared fields passed between parent and subgraphs (no messages here: each subgraph keeps its own)
    problem_statement: str = Field(default="")
    code: str = Field(default="")
    original_buggy_code: str = Field(default="")
    sample_test_cases: list = Field(default_factory=list)
    constraints:list[str]=Field(default_factory=list)

    # Diagnosis outputs
    diagnosis: str = Field(default="")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    diagnosis_counter: int = Field(default=0, ge=0)
    diagnose_pass: bool = Field(default=False)
    diagnosis_feedback: str = Field(default="")

    # Test-case generation outputs
    generated_test_cases: list[TestCase] = Field(default_factory=list)
    brute_force_solution: str = Field(default="")

    # Repair phase outputs
    corrected_code: str = Field(default="")
    corrected_code_feedback: str = Field(default="")
    solution_judge: bool = Field(default=False)
    repair_counter: int = Field(default=0, ge=0)
    previous_generated_solutions: list[str] = Field(default_factory=list)

class ParseOutput(BaseModel):
    language: str = Field(default="python")
    problem_statement: str = Field(default="")
    code: str = Field(default="")
    sample_test_cases: list[TestCase] = Field(default_factory=list)
    constraints:list[str]=Field(default_factory=list)

class ParseState(BaseModel):
    messages:Annotated[list[AnyMessage],add_messages]=Field(default_factory=list)
    raw_input:str=Field(default="")
    problem_statement: str = Field(default="")
    code: str = Field(default="")
    sample_test_cases: list[TestCase] = Field(default_factory=list)
    constraints:list[str]=Field(default_factory=list)


class ParseSchema(BaseModel):
    language: str = Field(default="python", description="Language the solution code is written in: c, cpp, java, javascript, python, go or rust")
    problem_statement: str = Field(default="")
    code: str = Field(default="")
    sample_test_cases: list[TestCase] = Field(default_factory=list)
    constraints:list[str]=Field(default_factory=list)


def parse(state:ParseState):
    sys_prompt="You are a parser from the given raw input you parse out the qeustion , the test cases , the solution code written ,constraints. You dont analyze or make up the information by yourself , strictly parse the gieven raw input into required fields, if something is missing pass it NULL. Also set language to the programming language the solution code is written in (c, cpp, java, javascript, python, go or rust)."
    hm=f"parse the given input {state.raw_input}"
    msgs=[SystemMessage(content=sys_prompt),HumanMessage(content=hm),*state.messages]
    res:ParseSchema=model.with_structured_output(ParseSchema).invoke(msgs)

    lang = res.language.strip().lower().replace("c++", "cpp")
    return{
        "language": lang if lang in LANGUAGE_IDS else "python",
        "problem_statement":res.problem_statement,
        "code":res.code,
        "sample_test_cases":res.sample_test_cases,
        "constraints":res.constraints
    }

parse_builder = StateGraph(ParseState, output_schema=ParseOutput)
parse_builder.add_node("parse", parse)


parse_builder.add_edge(START, "parse")
parse_builder.add_edge("parse", END)

parse_subgraph = parse_builder.compile()


class DiagnosisSubState(BaseModel):
    language: str = Field(default="python")
    # Private conversation history for diagnosis only
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    # Shared keys auto-mapped from/to DebuggerState by matching field names
    problem_statement: str = Field(default="")
    code: str = Field(default="")
    sample_test_cases: list = Field(default_factory=list)
    diagnosis: str = Field(default="")
    confidence: float = Field(default=0.0)
    diagnosis_counter: int = Field(default=0)
    diagnosis_feedback: str = Field(default="")
    constraints:list[str]=Field(default_factory=list)


class DiagnosisOutput(BaseModel):
    # Only the keys the diagnosis subgraph writes back to the parent
    diagnosis: str = Field(default="")
    confidence: float = Field(default=0.0)
    diagnosis_counter: int = Field(default=0)
    diagnosis_feedback: str = Field(default="")


class TestCaseSubState(BaseModel):
    language: str = Field(default="python")
    # Private conversation history for test-case generation only
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    # Shared keys auto-mapped from/to DebuggerState
    problem_statement: str = Field(default="")
    generated_test_cases: list[TestCase] = Field(default_factory=list)
    brute_force_solution: str = Field(default="")
    constraints:list[str]=Field(default_factory=list)


class TestCaseOutput(BaseModel):
    # Only the keys the test-case subgraph writes back to the parent
    generated_test_cases: list[TestCase] = Field(default_factory=list)
    brute_force_solution: str = Field(default="")


class RepairSubState(BaseModel):
    language: str = Field(default="python")
    # Private conversation history for repair + verification only
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    # Shared keys auto-mapped from/to DebuggerState
    problem_statement: str = Field(default="")
    original_buggy_code: str = Field(default="")
    diagnosis: str = Field(default="")
    generated_test_cases: list[TestCase] = Field(default_factory=list)
    brute_force_solution: str = Field(default="")
    corrected_code: str = Field(default="")
    corrected_code_feedback: str = Field(default="")
    solution_judge: bool = Field(default=False)
    repair_counter: int = Field(default=0, ge=0)
    previous_generated_solutions: list[str] = Field(default_factory=list)
    constraints:list[str]=Field(default_factory=list)


# ==============================================================================
# 2. PROMPTS AND HELPERS
# ==============================================================================

SYSTEM_PROMPT_DG = """
You decide whether a code repair needs more execution evidence. When visible
tests exist and none have run, call execute_code with sample test cases available. Run
one untested testcase per call. If a test passes, run the next untested test.
Stop after a failing result strongly supports the code-level diagnosis. Do not
rerun the same testcase with unchanged code. Use at most two tool calls. If no
tests are available, reason from the problem and code.

When the evidence is sufficient, do not include the repair. Return a diagnosis for the buggy program. Base the diagnosis on the code and
observations. Confidence measures diagnostic confidence, not proof of correctness.
Never claim a test passed unless a tool observation says it passed.

""".strip()

SYSTEM_PROMPT_parsed = """
take out the confidence and the diagnosis in the parsed format
 """

test_case_generation_system_prompt = """
you are a competitive programmer  ,
you write the brute force solution of the program which passes without thinking about the time complexity , focusing on generation of solution that gives correct answer
and after generation of solution
you think about the edge cases that can arise in a problem and then
generate the edge cases where a solution is more likely to fail
you are not going to generated the expected output only teh test cases
you make tool calls to validate the generated test cases and then get a expected outcome
by running brute_force_solution via execute_code on each stdin
 """

REPAIR_SYSTEM_PROMPT = """
You are an expert competitive programmer.
Given a problem statement, buggy code, its verified diagnosis, test cases, and a brute-force reference solution,
generate a clean, correct, and optimal solution in the language named in the prompt (Language line). Never switch to another language.
"""

VERIFY_REPAIR_SYSTEM_PROMPT = """
You are a strict code verifier.
Given a problem statement, test cases, a brute-force reference solution, and a candidate repaired solution,
you MUST execute the candidate code against the test cases using your tools and compare its output with the expected outputs / brute-force solution.
Do not rely on static reading alone—always run the code via tools before giving your final assessment.
"""


def format_problem_context(problem_statement: str, code: str, sample_test_cases: str) -> str:
    return (
        f"Problem:\n{problem_statement}\n\n"
        f"Buggy  program:\n{code}\n\n"
        f"Visible testcases:\n{sample_test_cases}\n"
    )


def lang_note(language: str) -> str:
    language = language or "python"
    lang_id = LANGUAGE_IDS.get(language, LANGUAGE_IDS["python"])
    return (
        f"Language: {language}. Write all code in {language} only. "
        f"When calling execute_code, use language_id={lang_id}."
    )


class DiagnosisVerification(BaseModel):
    is_valid: bool = Field(description="True if the diagnosis accurately explains why the code fails")
    feedback: str = Field(description="If False, explain what is wrong or missing in the diagnosis; empty if True")


class GeneratedTestCases(BaseModel):
    brute_force_solution: str = Field(description="Brute force reference solution code")
    test_cases: list[TestCase] = Field(description="List of validated edge-case and boundary test cases")


class RepairOutput(BaseModel):
    code: str = Field(description="Complete, corrected, and optimal solution code")


class RepairVerify(BaseModel):
    is_correct: bool = Field(default=False, description="True if the repaired code passes all test cases and matches brute force")
    feedback: str = Field(default="", description="Detailed explanation of any failing test cases or bugs; empty if True")


model_parsed_output = model.with_structured_output(Diagnosis)
testcase_generator_llm = model.with_structured_output(GeneratedTestCases)
verify_diagnosis_llm = model.with_structured_output(DiagnosisVerification)
repair_llm = model.with_structured_output(RepairOutput)
verify_repair_llm = model.with_structured_output(RepairVerify)


# ==============================================================================
# 3. SUBGRAPH 1: DIAGNOSIS PHASE (standard "messages" + built-in tools_condition)
# ==============================================================================

def diagnose(state: DiagnosisSubState) -> dict:
    context = format_problem_context(
        problem_statement=state.problem_statement,
        code=state.code,
        sample_test_cases=str(state.sample_test_cases),
    ) + "\n" + lang_note(state.language)
    msgs = [
        SystemMessage(content=SYSTEM_PROMPT_DG),
        HumanMessage(content=context),
        *state.messages,
    ]

    updates = []
    # The subgraph starts with empty messages on every run, so feedback is
    # added whenever it exists, not only when the last message is an AIMessage.
    if state.diagnosis_feedback:
        feedback_msg = HumanMessage(
            content=(
                f"Your previous diagnosis was rejected by the verifier.\n"
                f"Verifier feedback: {state.diagnosis_feedback}\n"
                f"Re-examine the code and test cases, run tools if needed, and provide a corrected diagnosis."
            )
        )
        msgs.append(feedback_msg)
        updates.append(feedback_msg)

    response = model_with_tools.invoke(msgs)
    updates.append(response)

    return {
        "messages": updates,
        "diagnosis_feedback": "",
    }


def parsedout(state: DiagnosisSubState) -> dict:
    final_analysis = state.messages[-1].text
    msgs = [
        SystemMessage(content=SYSTEM_PROMPT_parsed),
        HumanMessage(content=f"Extract the diagnosis and confidence from this analysis:\n\n{final_analysis}"),
    ]
    temp: Diagnosis = model_parsed_output.invoke(msgs)
    return {
        "confidence": temp.confidence,
        "diagnosis": temp.diagnosis,
        "diagnosis_counter": state.diagnosis_counter + 1,
    }


diag_builder = StateGraph(DiagnosisSubState, output_schema=DiagnosisOutput)
diag_builder.add_node("diagnose", diagnose)
diag_builder.add_node("tools", ToolNode(tools))
diag_builder.add_node("parsedout", parsedout)

diag_builder.add_edge(START, "diagnose")
diag_builder.add_conditional_edges(
    "diagnose",
    tools_condition,
    {"tools": "tools", END: "parsedout"},
)
diag_builder.add_edge("tools", "diagnose")
diag_builder.add_edge("parsedout", END)

diagnosis_subgraph = diag_builder.compile()


# ==============================================================================
# 4. SUBGRAPH 2: TEST-CASE GENERATION PHASE
# ==============================================================================

def tc_worker(state: TestCaseSubState) -> dict:
    hm = f"For the given problem:\n{state.problem_statement}\n\nGenerate a brute force solution, create edge test cases, and validate them using tools.\n" + lang_note(state.language)
    msgs = [
        SystemMessage(content=test_case_generation_system_prompt),
        HumanMessage(content=hm),
        *state.messages,
    ]
    return {"messages": [model_with_tools.invoke(msgs)]}


def tc_parser(state: TestCaseSubState) -> dict:
    final_tc_report = state.messages[-1].text
    msgs = [
        SystemMessage(content="Extract the brute force solution and verified test cases."),
        HumanMessage(content=f"Extract from this report:\n\n{final_tc_report}"),
    ]
    result: GeneratedTestCases = testcase_generator_llm.invoke(msgs)
    return {
        "generated_test_cases": result.test_cases,
        "brute_force_solution": result.brute_force_solution,
    }


def tc_gate(state: TestCaseSubState) -> str:
    # On a diagnosis retry the parent re-runs this subgraph only to satisfy the
    # join before verify_diagnosis. Test cases already exist, so skip the work.
    if state.generated_test_cases:
        return END
    return "tc_worker"


tc_builder = StateGraph(TestCaseSubState, output_schema=TestCaseOutput)
tc_builder.add_node("tc_worker", tc_worker)
tc_builder.add_node("tools", ToolNode(tools))
tc_builder.add_node("tc_parser", tc_parser)

tc_builder.add_conditional_edges(START, tc_gate, {"tc_worker": "tc_worker", END: END})
tc_builder.add_conditional_edges(
    "tc_worker",
    tools_condition,
    {"tools": "tools", END: "tc_parser"},
)
tc_builder.add_edge("tools", "tc_worker")
tc_builder.add_edge("tc_parser", END)

tc_subgraph = tc_builder.compile()


# ==============================================================================
# 5. SUBGRAPH 3: REPAIR AND VERIFY PHASE
# ==============================================================================

def verify_diagnosis(state: DebuggerState) -> dict:
    msgs = [
        SystemMessage(content="You are a verifier, verify the diagnosis with the help of the test_cases , do not give the solution , just check if the diagnosis is correct or not "),
        HumanMessage(content=f"verify {state.diagnosis} for the {state.problem_statement} and {state.code} on the basis of the {state.sample_test_cases} & {state.generated_test_cases}, whether correct or not and give the reason behind this\n{lang_note(state.language)}"),
    ]
    ans: DiagnosisVerification = verify_diagnosis_llm.invoke(msgs)
    return {
        "diagnose_pass": ans.is_valid,
        "diagnosis_feedback": ans.feedback,
    }


def repair_node(state: RepairSubState) -> dict:
    prompt = (
        f"{lang_note(state.language)}\n\n"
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
            f"Run this candidate solution on all test cases using your tools and report whether every test passes.\n"
            f"{lang_note(state.language)}"
        )
    )

    return {
        "corrected_code": result.code,
        "repair_counter": state.repair_counter + 1,
        "previous_generated_solutions": previous_solutions,
        "messages": [candidate_msg],
    }


def verify_repair_worker(state: RepairSubState) -> dict:
    test_cases_str = str([tc.model_dump() for tc in state.generated_test_cases])
    static_context = (
        f"Problem Statement:\n{state.problem_statement}\n\n"
        f"Verified Test Cases:\n{test_cases_str}\n\n"
        f"Brute Force Solution:\n{state.brute_force_solution}\n\n"
        f"{lang_note(state.language)}\n"
    )

    msgs = [
        SystemMessage(content=VERIFY_REPAIR_SYSTEM_PROMPT),
        HumanMessage(content=static_context),
        *state.messages,
    ]
    return {"messages": [model_with_tools.invoke(msgs)]}


def verify_repair_pc(state: RepairSubState) -> dict:
    last_msg_text = state.messages[-1].text

    msgs = [
        SystemMessage(content="Extract the final verification verdict and feedback from the verifier's report."),
        HumanMessage(content=f"Verifier Report:\n{last_msg_text}\n\nExtract is_correct and feedback."),
    ]
    res: RepairVerify = verify_repair_llm.invoke(msgs)

    return {
        "solution_judge": res.is_correct,
        "corrected_code_feedback": res.feedback,
    }


def verify_repair_edge(state: RepairSubState) -> str:
    if state.solution_judge:
        return END
    if state.repair_counter >= 5:
        return END
    return "repair_node"


repair_builder = StateGraph(RepairSubState)
repair_builder.add_node("repair_node", repair_node)
repair_builder.add_node("verify_repair_worker", verify_repair_worker)
repair_builder.add_node("tools", ToolNode(tools))
repair_builder.add_node("verify_repair_pc", verify_repair_pc)

repair_builder.add_edge(START, "repair_node")
repair_builder.add_edge("repair_node", "verify_repair_worker")
repair_builder.add_conditional_edges(
    "verify_repair_worker",
    tools_condition,
    {"tools": "tools", END: "verify_repair_pc"},
)
repair_builder.add_edge("tools", "verify_repair_worker")
repair_builder.add_conditional_edges(
    "verify_repair_pc",
    verify_repair_edge,
    {"repair_node": "repair_node", END: END},
)

repair_subgraph = repair_builder.compile()


# ==============================================================================
# 6. PARENT ORCHESTRATOR GRAPH
# ==============================================================================

def verify_edge(state: DebuggerState):
    if state.diagnosis_counter >= 5:
        return END
    if state.diagnose_pass is False:
        # Retry both parallel phases so the join in front of verify_diagnosis
        # receives one result from each of them again.
        return ["diagnosis_phase", "tc_phase"]
    return "repair_phase"


parent_builder = StateGraph(DebuggerState)

parent_builder.add_node("parse",parse_subgraph)
parent_builder.add_node("diagnosis_phase", diagnosis_subgraph)
parent_builder.add_node("tc_phase", tc_subgraph)
parent_builder.add_node("verify_diagnosis", verify_diagnosis)
parent_builder.add_node("repair_phase", repair_subgraph)

#0 parse 

parent_builder.add_edge(START,"parse")
# 1. Parallel start: both subgraphs run after the parse parallely
parent_builder.add_edge("parse", "diagnosis_phase")
parent_builder.add_edge("parse", "tc_phase")

# 2. Join: verify_diagnosis waits until BOTH subgraphs have finished
parent_builder.add_edge(["diagnosis_phase", "tc_phase"], "verify_diagnosis")

# 3. Verify diagnosis -> retry both phases OR advance to repair
parent_builder.add_conditional_edges("verify_diagnosis", verify_edge)

# 4. Repair subgraph runs its own loop, then the graph ends
parent_builder.add_edge("repair_phase", END)

graph = parent_builder.compile()

test_raw_input=""" 

You are given a 0-indexed integer array nums of length n.

The average difference of the index i is the absolute difference between the average of the first i + 1 elements of nums and the average of the last n - i - 1 elements. Both averages should be rounded down to the nearest integer.

Return the index with the minimum average difference. If there are multiple such indices, return the smallest one.

Note:

The absolute difference of two numbers is the absolute value of their difference.
The average of n elements is the sum of the n elements divided (integer division) by n.
The average of 0 elements is considered to be 0.
 

Example 1:

Input: nums = [2,5,3,9,5,3]
Output: 3
Explanation:
- The average difference of index 0 is: |2 / 1 - (5 + 3 + 9 + 5 + 3) / 5| = |2 / 1 - 25 / 5| = |2 - 5| = 3.
- The average difference of index 1 is: |(2 + 5) / 2 - (3 + 9 + 5 + 3) / 4| = |7 / 2 - 20 / 4| = |3 - 5| = 2.
- The average difference of index 2 is: |(2 + 5 + 3) / 3 - (9 + 5 + 3) / 3| = |10 / 3 - 17 / 3| = |3 - 5| = 2.
- The average difference of index 3 is: |(2 + 5 + 3 + 9) / 4 - (5 + 3) / 2| = |19 / 4 - 8 / 2| = |4 - 4| = 0.
- The average difference of index 4 is: |(2 + 5 + 3 + 9 + 5) / 5 - 3 / 1| = |24 / 5 - 3 / 1| = |4 - 3| = 1.
- The average difference of index 5 is: |(2 + 5 + 3 + 9 + 5 + 3) / 6 - 0| = |27 / 6 - 0| = |4 - 0| = 4.
The average difference of index 3 is the minimum average difference so return 3.
Example 2:

Input: nums = [0]
Output: 0
Explanation:
The only index is 0 so return 0.
The average difference of index 0 is: |0 / 1 - 0| = |0 - 0| = 0.
 

Constraints:

1 <= nums.length <= 105
0 <= nums[i] <= 105



int minimumAverageDifference(vector<int>& nums) {
        long long mod=1e9;
        int n = nums.size();
        vector<long long> presum(n, 0);
        presum[0] = nums[0];
        vector<long long > suffsum(n, 0);
        suffsum[n - 1] = nums[n - 1];
        for (int i = 1; i < n; i++) {
            presum[i] = (presum[i - 1]%mod + nums[i]%mod)%mod;
        }

        for (int i = n - 2; i >= 0; i--) {
            suffsum[i] = (suffsum[i + 1]%mod + nums[i]%mod)%mod;
        }

        int small = 1e9;
        int ind=-1;
        for (int i = 0; i < n - 1; i++) {
            long long avg1 = round((presum[i]) / (i + 1));
       
            long long avg2 = round((suffsum[i + 1]) /( n - i - 1));
           
            int absd = abs(avg1 - avg2);
            if(absd<small){
                small=absd;
                ind=i;
            }
        }

        // heremissed the last index 

                    long long avg1 = round((presum[n-1]) / (n));
            int absd = abs(avg1);
            if(absd<small){
                small=absd;
                ind=n-1;
            }

        return ind;
    }
"""
# result = graph.invoke({
#     "problem_statement": problem,
#     "code": buggy_code,
#     "original_buggy_code": buggy_code,
#     "sample_test_cases": test_cases,
# })

if __name__ == "__main__":
    result = graph.invoke({"raw_input": test_raw_input})
    print(result)

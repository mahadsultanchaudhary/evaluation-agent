import os
import json
import sys
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

# 1. Exact Sandbox vs Production Path Definitions
IS_LOCAL_SANDBOX = os.path.exists("./sandbox/input/tasks.json")
INPUT_PATH = "./sandbox/input/tasks.json" if IS_LOCAL_SANDBOX else "/input/tasks.json"
OUTPUT_PATH = "./sandbox/output/results.json" if IS_LOCAL_SANDBOX else "/output/results.json"
TMP_OUTPUT_PATH = "./sandbox/output/results.json.tmp" if IS_LOCAL_SANDBOX else "/output/results.json.tmp"

def load_environment():
    """Extracts mandatory environment variables injected by the evaluation harness."""
    try:
        config = {
            "api_key": os.environ["FIREWORKS_API_KEY"],
            "base_url": os.environ["FIREWORKS_BASE_URL"],
            "allowed_models": os.environ["ALLOWED_MODELS"].split(",")
        }
        return config
    except KeyError as e:
        print(f"Critical Configuration Error: Missing mandatory variable {e}", file=sys.stderr)
        sys.exit(1)

def evaluate_local_heuristics(prompt: str) -> str:
    """Intercepts basic math queries locally for zero remote tokens."""
    p = prompt.strip().lower()
    math_match = re.search(r'(?:what is|calculate|evaluate)?\s*([\d\s\+\-\*\/\(\)\.]+)\s*\??$', p)
    if math_match and any(op in math_match.group(1) for op in ['+', '-', '*', '/']):
        expr = math_match.group(1).strip()
        if re.match(r'^[\d\s\+\-\*\/\(\)\.]+$', expr):
            try:
                result = eval(expr)
                return str(result)
            except Exception:
                pass                
    return None #type ignore

def classify_task_category(prompt: str) -> int:
    """Maps prompts to functional buckets. Expanded keywords catch implicit code tasks."""
    p = prompt.lower()
    
    # Category 6 & 8: Coding / System Engineering
    if any(k in p for k in ["bug", "debug", "error", "traceback", "fix", "runtimeerror"]):
        return 6
    if any(k in p for k in ["write a function", "code implementation", "python script", "implement a class", "asyncio", "import ", "def ", "class "]):
        return 8
        
    # Remaining functional categories
    if any(k in p for k in ["summarise", "summarize", "synopsis", "abstract", "gist"]):
        return 4
    if any(k in p for k in ["ner", "named entity", "extract", "label entities", "organizations", "locations"]):
        return 5
    if any(k in p for k in ["calculate", "percentage", "arithmetic", "ratio", "math", "equation"]):
        return 2
    if any(k in p for k in ["puzzle", "deduce", "logic", "all conditions", "knights and knaves", "clues"]):
        return 7
    if any(k in p for k in ["sentiment", "positive", "negative", "neutral", "label the tone"]):
        return 3
        
    return 1

def get_routing_blueprint(category: int, allowed_models: list) -> tuple:
    """
    Dynamically maps task categories to valid models and allocations.
    Instructs code models to output inside predictable markdown blocks.
    """
    def select_model(keyword):
        for model in allowed_models:
            if keyword in model.lower():
                return model
        return allowed_models[0]

    minimax = select_model("minimax")
    kimi = select_model("kimi")

    # Rigidly optimized system prompts targeting extreme brevity
    blueprints = {
        1: (minimax, "You are a factual database. Return ONLY the direct factual answer to the query. Never include introductory text, meta commentary, or greetings.", 400),
        
        2: (kimi, "You are a pure mathematical execution core. Calculate the expression internally. Output ONLY the final numeric or algebraic solution value. Zero text explanations allowed.", 150),
        
        3: (minimax, "Classify the sentiment of the text. Respond strictly in this format: 'Sentiment: <Positive/Negative/Mixed> - <One sentence explanation>'. Do not include any other meta text.", 150),
        
        4: (minimax, "Condense the target text to the requested constraints. Provide ONLY the condensed text.", 500),
        
        5: (minimax, "Extract the requested entities into raw structured JSON. Return ONLY valid JSON matching the requested fields. Do not add markdown blocks.", 500),
        
        6: (kimi, "You are an expert software engineer. Identify the bug and write the corrected Python implementation. You must enclose your entire final corrected code within standard ```python and ``` markdown blocks.", 1500),
        
        7: (kimi, "Evaluate all logical rules sequentially. Output ONLY a single sentence containing the final resolved logical conclusion.", 150),
        
        8: (kimi, "You are an expert automated code generator. Write the complete implementation fulfilling the requested feature. You must enclose your entire final Python code within standard ```python and ``` markdown blocks.", 2000)
    }
    
    return blueprints.get(category, (minimax, "Provide the shortest direct answer possible.", 400))

def extract_clean_code(raw_response: str) -> str:
    """Extracts code blocks safely from reasoning model outputs, ignoring text monologues."""
    # Look for code trapped inside standard markdown blocks
    match = re.search(r'```python\s*(.*?)\s*```', raw_response, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # Fallback: If no markdown wrappers are found, clean up basic markdown ticks or return raw
    cleaned = re.sub(r'^```python\s*', '', raw_response)
    cleaned = re.sub(r'\s*```$', '', cleaned)
    return cleaned.strip()

def process_single_task(task: dict, config: dict) -> dict:
    task_id = task.get("task_id")
    prompt = task.get("prompt", "")
    
    local_answer = evaluate_local_heuristics(prompt)
    if local_answer is not None:
        return {"task_id": task_id, "answer": local_answer}
        
    category = classify_task_category(prompt)
    model_id, system_prompt, max_tokens = get_routing_blueprint(category, config["allowed_models"])
    
    client = OpenAI(
        api_key=config["api_key"],
        base_url=config["base_url"]
    )
    
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        kwargs = {
            "model": model_id,
            "messages": messages,
            "temperature": 0.1, 
            "max_tokens": max_tokens
        }

        response = client.chat.completions.create(**kwargs)
        answer = response.choices[0].message.content
        
        # Post-process code categories to strip away reasoning thoughts and monologues
        if category in [6, 8]:
            answer = extract_clean_code(answer)
        
        return {"task_id": task_id, "answer": answer}
        
    except Exception as e:
        print(f"Harness Processing Warning (Task {task_id}): {e}", file=sys.stderr)
        return {"task_id": task_id, "answer": "Processing pipeline fallback default."}

def main():
    config = load_environment()
    
    if not os.path.exists(INPUT_PATH):
        print(f"Target runtime file missing at: {INPUT_PATH}", file=sys.stderr)
        sys.exit(1)
        
    with open(INPUT_PATH, "r") as f:
        tasks = json.load(f)
        
    results = []
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(process_single_task, task, config): task for task in tasks}
        for future in as_completed(futures):
            results.append(future.result())
            
    os.makedirs(os.path.dirname(TMP_OUTPUT_PATH), exist_ok=True)
    with open(TMP_OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
        
    os.rename(TMP_OUTPUT_PATH, OUTPUT_PATH)
    print("Agent engine processed structural payload successfully. Graceful shutdown.")
    sys.exit(0)

if __name__ == "__main__":
    main()
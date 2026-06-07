"""Quick standalone check: CoT vs GoT on 5 math word problems, no frills."""
import sys, json
sys.path.insert(0, '.')
from dotenv import load_dotenv
load_dotenv()
from got.llm import OpenAILLM
from tasks.math_problems import MathProblemsTask
from baselines.cot import ChainOfThought
from got.controller import GoTController

llm = OpenAILLM()
task = MathProblemsTask()
instances = task.generate_instances(n=5)

results = []
for i, inst in enumerate(instances):
    prompt = task.build_task_prompt(inst['problem_text'])
    cot_r = ChainOfThought(llm).run(prompt)
    got_r = GoTController(llm, max_depth=3, branching_factor=2).run(
        prompt, 'Solve step by step, break into sub-calculations'
    )
    cot_ans = task.extract_answer(cot_r['answer'])
    got_ans = task.extract_answer(got_r['best_answer'])
    cot_s = task.evaluate(cot_ans, inst['correct_answer'])
    got_s = task.evaluate(got_ans, inst['correct_answer'])

    result = {
        'instance': i,
        'problem': inst['problem_text'],
        'correct': inst['correct_answer'],
        'cot_answer': cot_ans,
        'got_answer': got_ans,
        'cot_exact': cot_s['exact_match'],
        'got_exact': got_s['exact_match'],
        'cot_score': cot_s['partial_score'],
        'got_score': got_s['partial_score'],
        'got_calls': got_r['total_llm_calls']
    }
    results.append(result)
    print(f"Instance {i}: correct={inst['correct_answer']:.2f} | CoT={cot_ans} {cot_s['exact_match']} | GoT={got_ans} {got_s['exact_match']} | calls={got_r['total_llm_calls']}")

json.dump(results, open('results/math_results.json', 'w'), indent=2)
print("CoT exact: " + str(sum(r['cot_exact'] for r in results)) + "/5")
print("GoT exact: " + str(sum(r['got_exact'] for r in results)) + "/5")

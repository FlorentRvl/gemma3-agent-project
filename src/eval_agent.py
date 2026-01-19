from langchain.evaluation import load_evaluator
from langchain_openai import ChatOpenAI # Or another LLM

evaluator = load_evaluator("labeled_criteria", criteria="correctness", llm=ChatOpenAI())

# Usage
res = evaluator.evaluate_strings(
    input="How do I reset my password?",
    prediction="Click the forgot password button on the login page.",
    reference="To reset your password, click on 'Forgot Password' at the login screen and follow the email instructions."
)

print(f"Score: {res['score']}") # 1 for correct, 0 for incorrect
print(f"Reasoning: {res['reasoning']}")
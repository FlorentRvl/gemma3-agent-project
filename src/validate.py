from unsloth import FastLanguageModel
import torch
import json

# 1. Load Model & Tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "models/gemma3-finetuned-final", # Path to your saved adapters
    max_seq_length = 2048,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model)

# 2. Load Validation Data
# We recommend taking 5-10 samples from your processed JSONL
with open("data/processed/train.jsonl", "r") as f:
    val_data = [json.loads(line) for line in f.readlines()][:5]

def evaluate():
    correct_count = 0
    print("\n--- Starting Validation ---\n")
    
    for i, entry in enumerate(val_data):
        # Extract the user part for testing
        full_text = entry['text']
        prompt = full_text.split("<start_of_turn>model")[0] + "<start_of_turn>model\n"
        expected = full_text.split("<start_of_turn>model\n")[1].replace("<end_of_turn>", "")

        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        outputs = model.generate(**inputs, max_new_tokens=64)
        prediction = tokenizer.decode(outputs[0], skip_special_tokens=True).split("model\n")[-1]

        # Simple verification: Check if major words overlap
        # In a real project, use 'bert_score' or 'rouge'
        print(f"Test {i+1}:")
        print(f"Input: {prompt[:50]}...")
        print(f"Expected: {expected[:50]}...")
        print(f"Actual:   {prediction[:50]}...")
        
        # Binary check (rough estimation)
        if any(word in prediction.lower() for word in expected.lower().split()[:3]):
            correct_count += 1
            print("✅ Likely Correct")
        else:
            print("❌ Potential Mismatch")
        print("-" * 20)

    accuracy = (correct_count / len(val_data)) * 100
    print(f"\nFinal Validation Accuracy: {accuracy}%")

if __name__ == "__main__":
    evaluate()
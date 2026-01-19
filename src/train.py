from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

def run_training():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "unsloth/gemma-3-4b-it",
        max_seq_length = 2048,
        load_in_4bit = True,
    )
    
    # Add LoRA adapters
    model = FastLanguageModel.get_peft_model(model, r=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])

    # Load our preprocessed dataset
    dataset = load_dataset("json", data_files="data/processed/train.jsonl", split="train")

    trainer = SFTTrainer(
        model = model,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = 2048,
        args = TrainingArguments(
            output_dir = "models/gemma3-finetuned",
            per_device_train_batch_size = 2,
            learning_rate = 2e-4,
            num_train_epochs = 1,
            save_strategy = "steps",
            save_steps = 50,
        ),
    )
    
    trainer.train()
    model.save_pretrained("models/gemma3-finetuned-final")

if __name__ == "__main__":
    run_training()
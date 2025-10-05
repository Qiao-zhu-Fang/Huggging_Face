# biobert_gpu.py
# ============================================================
# GPU-enabled BioBERT Token Classification (BC5CDR dataset)
# - Auto-detect GPU and print "Using CUDA" / "Using CPU"
# - Auto-save final model to ./biobert-ner-bio/checkpoint-final/
# - predict_from_saved_model(text) to load saved model and run inference
# ============================================================

# 如果還沒安裝套件，可以先執行：
# pip install datasets transformers nltk accelerate

import os
import nltk
nltk.download("punkt")

from datasets import load_dataset, concatenate_datasets, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
import torch
import transformers

# ======== 環境與版本檢查 ========
print("=" * 60)
print(f"Transformers version: {transformers.__version__}")
try:
    import accelerate
    print(f"Accelerate version: {accelerate.__version__}")
except Exception:
    print("⚠️ accelerate 未安裝，建議執行：pip install accelerate")
print("=" * 60)

# ======== 自動偵測 GPU ========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print("Using CUDA (GPU) ->", torch.cuda.get_device_name(0))
    torch.backends.cudnn.benchmark = True
else:
    print("Using CPU")

# ======== 載入 BC5CDR 資料集 ========
print("📘 Loading BC5CDR dataset...")
ds = load_dataset("bigbio/bc5cdr", name="bc5cdr_bigbio_kb", trust_remote_code=True)
full_dataset = concatenate_datasets([ds["train"], ds["validation"], ds["test"]])
splits = full_dataset.train_test_split(test_size=0.3, seed=42)
splits2 = splits["test"].train_test_split(test_size=0.3333, seed=42)
dataset = DatasetDict({
    "train": splits["train"],
    "test": splits2["train"],
    "validation": splits2["test"],
})
print("✅ Dataset loaded successfully.")

# ======== 定義 BIO 標籤 ========
unique_entity_types = {"Disease", "Chemical"}
label_list = ["O"] + [f"{p}-{t}" for t in sorted(unique_entity_types) for p in ["B", "I"]]
label2id = {label: i for i, label in enumerate(label_list)}
id2label = {i: label for label, i in label2id.items()}

# ======== BIO 標籤對應函數 ========
def get_bio_labels(text, entities, tokenizer):
    tokenized = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=512)
    labels = ["O"] * len(tokenized["input_ids"])
    offset_mapping = tokenized["offset_mapping"]

    for ent in entities:
        ent_start, ent_end = ent["offsets"][0]
        ent_type = ent["type"]
        for i, (start, end) in enumerate(offset_mapping):
            if start is None or end is None:
                continue
            if start >= ent_end:
                break
            if end <= ent_start:
                continue
            if start >= ent_start and end <= ent_end:
                labels[i] = "B-" + ent_type if labels[i] == "O" else "I-" + ent_type
    return labels, tokenized

# ======== Tokenization ========
print("🔄 Tokenizing and labeling dataset...")
tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1", use_fast=True)

def tokenize_and_label(example):
    text = example["passages"][0]["text"][0]
    entities = example["entities"]
    bio_labels, tokenized = get_bio_labels(text, entities, tokenizer)
    tokenized["labels"] = [label2id.get(l, 0) for l in bio_labels]
    return tokenized

encoded_dataset = dataset.map(tokenize_and_label, remove_columns=dataset["train"].column_names)
print("✅ Tokenization complete.")

# ======== 載入模型 ========
model = AutoModelForTokenClassification.from_pretrained(
    "dmis-lab/biobert-base-cased-v1.1",
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id,
)
model.to(device)

# ======== 訓練設定 ========
data_collator = DataCollatorForTokenClassification(tokenizer)
training_args = TrainingArguments(
    output_dir="./biobert-ner-bio",
    evaluation_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=4,
    weight_decay=0.01,
    save_total_limit=2,
    save_strategy="epoch",
    fp16=torch.cuda.is_available(),
    logging_dir="./logs",
    logging_steps=10,
)

# ======== 開始訓練 ========
print("🚀 Starting training...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)
trainer.train()
print("✅ Training complete!")

# ======== 自動儲存最終模型 ========
final_dir = "./biobert-ner-bio/checkpoint-final"
os.makedirs(final_dir, exist_ok=True)
print(f"📁 Saving final model to {final_dir} ...")
trainer.save_model(final_dir)
tokenizer.save_pretrained(final_dir)
print("✅ Model saved successfully.")

# ======== 推論函數（從已訓練模型載入） ========
def predict_from_saved_model(text, model_dir=final_dir):
    """
    Load the saved model & tokenizer to predict entities from text.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc)
    preds = torch.argmax(outputs.logits, dim=-1)[0].cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])

    print("\n=== Predicted Entities ===")
    for token, pred_id in zip(tokens, preds):
        label = model.config.id2label[pred_id]
        if label != "O":
            print(f"{token}: {label}")
    print("===================================")

# ======== 測試用 ========
if __name__ == "__main__":
    sample_text = "Aspirin is used to treat headache and inflammation."
    try:
        predict_from_saved_model(sample_text)
    except Exception as e:
        print("⚠️ 推論失敗（可能還沒訓練完）:", e)

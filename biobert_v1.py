# biobert_gpu.py
# ============================================================
# GPU-enabled BioBERT Token Classification (BC5CDR dataset)
# - Auto-detect GPU and print "Using CUDA" / "Using CPU"
# - Auto-save final model to ./biobert-ner-bio/checkpoint-final/
# - predict_from_saved_model(text) to load saved model and run inference
# Author: ChatGPT (adapted from user's biobert.py)
# ============================================================

# 安裝必要套件（若未安裝可取消註解以下一行）
# !pip install datasets transformers nltk accelerate

import os
import nltk
nltk.download("punkt")

from datasets import load_dataset, concatenate_datasets, DatasetDict
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification
from transformers import TrainingArguments, Trainer
import torch
import transformers

# ======== 版本檢查 (optional) ========
print("=" * 60)
print(f"Transformers version: {transformers.__version__}")
print(f"Transformers path: {transformers.__file__}")

try:
    import accelerate
    print(f"Accelerate version: {accelerate.__version__}")
    major, minor, patch = map(int, accelerate.__version__.split(".")[:3])
    if (major == 0 and minor < 26):
        print("\n⚠️ Accelerate 版本太舊，請執行以下指令更新：\n  pip install --upgrade accelerate\n")
except Exception:
    print("\n⚠️ 未安裝 accelerate 或無法取得版本資訊，請考慮安裝 accelerate\n")
print("=" * 60)

# ======== Device auto-detect ========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print("Using CUDA (GPU) ->", torch.cuda.get_device_name(0))
    # optional: speed tweaks
    torch.backends.cudnn.benchmark = True
else:
    print("Using CPU")

# ======== 1. 載入並合併資料集 ========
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

# ======== 2. 定義 BIO 標籤與映射 ========
unique_entity_types = {"Disease", "Chemical"}
label_list = ["O"] + [f"{prefix}-{etype}" for etype in sorted(unique_entity_types) for prefix in ["B", "I"]]
label2id = {label: i for i, label in enumerate(label_list)}
id2label = {i: label for label, i in label2id.items()}

# ======== 3. 將 char-level entities 對應到 token-level BIO labels ========
def get_bio_labels(text, entities, tokenizer):
    tokenized = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=512)
    labels = ["O"] * len(tokenized["input_ids"])
    offset_mapping = tokenized["offset_mapping"]

    for ent in entities:
        # entities format from bigbio/bc5cdr: ent['offsets'] is list of (start,end)
        ent_start = ent["offsets"][0][0]
        ent_end = ent["offsets"][0][1]
        ent_type = ent["type"]

        for i, (start, end) in enumerate(offset_mapping):
            if start is None or end is None:
                continue
            if start >= ent_end:
                break
            if end <= ent_start:
                continue
            if start >= ent_start and end <= ent_end:
                if labels[i] == "O":
                    labels[i] = f"B-{ent_type}"
                else:
                    labels[i] = f"I-{ent_type}"
    return labels, tokenized

# ======== 4. Tokenization + Labeling ========
print("🔄 Tokenizing and labeling dataset...")
tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1", use_fast=True)

def tokenize_and_label(example):
    text = example["passages"][0]["text"][0]
    entities = example["entities"]
    bio_labels, tokenized = get_bio_labels(text, entities, tokenizer)
    label_ids = [label2id.get(label, 0) for label in bio_labels]
    tokenized["labels"] = label_ids
    return tokenized

encoded_dataset = dataset.map(tokenize_and_label, remove_columns=dataset["train"].column_names, batched=False)
print("✅ Tokenization complete.")

# ======== 5. 載入模型 ========
model = AutoModelForTokenClassification.from_pretrained(
    "dmis-lab/biobert-base-cased-v1.1",
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id,
)

# move model to device (Trainer handles this, but keep consistent when doing manual inference)
model.to(device)

# ======== 6. 訓練設定 ========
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
    logging_dir="./logs",
    logging_steps=10,
    save_strategy="epoch",  # keep intermediate checkpoints per epoch
    fp16=torch.cuda.is_available(),  # use mixed precision when possible
)

# ======== 7. 訓練模型 ========
print("🚀 Starting training... (this will use GPU if available)")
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

# ======== 8. 強制儲存最終模型到 checkpoint-final ========
final_dir = "./biobert-ner-bio/checkpoint-final"
os.makedirs(final_dir, exist_ok=True)
print(f"📁 Saving final model & tokenizer to {final_dir} ...")
trainer.save_model(final_dir)            # saves model + config
tokenizer.save_pretrained(final_dir)     # saves tokenizer
print("✅ Final model saved.")

# ======== 9. 原地推論函數（使用目前記憶體中的 model & tokenizer） ========
def predict(text):
    model.eval()
    # tokenization with offsets and word ids
    enc = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=512, return_tensors="pt")
    offset_mapping = enc.pop("offset_mapping")
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc)
    logits = outputs.logits  # (1, seq_len, num_labels)
    preds = torch.argmax(logits, dim=-1)[0].cpu().tolist()  # seq_len

    # reconstruct tokens & entities
    # use tokenizer.convert_ids_to_tokens on the original input_ids
    input_ids = enc["input_ids"][0].cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    word_ids = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=512).word_ids()

    entities = []
    current_entity = ""
    current_label = None

    # iterate through tokens (skip special tokens where word_ids is None)
    for tidx, (widx, pred_id, token) in enumerate(zip(word_ids, preds, tokens)):
        if widx is None:
            continue
        label = id2label.get(pred_id, "O")
        if label.startswith("B-"):
            if current_entity:
                entities.append((current_entity, current_label))
            # start new
            current_entity = token.replace("##", "")
            current_label = label.split("-", 1)[1]
        elif label.startswith("I-") and current_label == label.split("-", 1)[1]:
            current_entity += token.replace("##", "")
        else:
            if current_entity:
                entities.append((current_entity, current_label))
                current_entity = ""
                current_label = None

    if current_entity:
        entities.append((current_entity, current_label))

    print("\n=== Predicted Entities (in-memory model) ===")
    if entities:
        for ent, lab in entities:
            print(f"{ent}: {lab}")
    else:
        print("No entities found.")
    return entities

# ======== 10. 從已儲存模型載入並推論 ========
def predict_from_saved_model(text, model_dir=final_dir):
    """
    Load model/tokenizer from model_dir and run inference.
    Auto-uses CUDA if available.
    """
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Saved model directory not found: {model_dir}")

    print(f"Loading model from {model_dir} ...")
    loaded_tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    loaded_model = AutoModelForTokenClassification.from_pretrained(model_dir)
    loaded_model.to(device)
    loaded_model.eval()

    enc = loaded_tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=512, return_tensors="pt")
    offset_mapping = enc.pop("offset_mapping")
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = loaded_model(**enc)
    logits = outputs.logits
    preds = torch.argmax(logits, dim=-1)[0].cpu().tolist()
    input_ids = enc["input_ids"][0].cpu().tolist()
    tokens = loaded_tokenizer.convert_ids_to_tokens(input_ids)
    word_ids = loaded_tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=512).word_ids()

    entities = []
    current_entity = ""
    current_label = None

    for tidx, (widx, pred_id, token) in enumerate(zip(word_ids, preds, tokens)):
        if widx is None:
            continue
        label = id2label.get(pred_id, "O")
        if label.startswith("B-"):
            if current_entity:
                entities.append((current_entity, current_label))
            current_entity = token.replace("##", "")
            current_label = label.split("-", 1)[1]
        elif label.startswith("I-") and current_label == label.split("-", 1)[1]:
            current_entity += token.replace("##", "")
        else:
            if current_entity:
                entities.append((current_entity, current_label))
                current_entity = ""
                current_label = None

    if current_entity:
        entities.append((current_entity, current_label))

    print("\n=== Predicted Entities (from saved model) ===")
    if entities:
        for ent, lab in entities:
            print(f"{ent}: {lab}")
    else:
        print("No entities found.")
    return entities

# ======== 11. 範例測試 ========
if __name__ == "__main__":
    # 測試：你可以在 VSCode 中執行此檔案以訓練，或在訓練結束後用 predict_from_saved_model 做推論
    sample_text = "Aspirin is used to treat headache and inflammation."
    # 若希望直接在記憶體 model 上測試（訓練剛結束時可用）
    try:
        predict(sample_text)
    except Exception as e:
        print("In-memory predict failed (perhaps model not loaded into memory):", e)

    # 從已儲存 checkpoint-final 測試（若已儲存）
    try:
        predict_from_saved_model(sample_text)
    except Exception as e:
        print("predict_from_saved_model failed (maybe no saved final model yet):", e)


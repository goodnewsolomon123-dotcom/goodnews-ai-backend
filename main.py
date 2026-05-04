import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from unsloth import FastLanguageModel
import torch

app = FastAPI(title="Goodnews Ai Pro API")

# Get token from environment variables (Railway sets this)
HF_TOKEN = os.getenv("HF_TOKEN")

print("🚀 Loading Goodnews Ai Pro...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "Goodnews1/goodnews-ai-pro",
    max_seq_length = 2048,
    load_in_4bit = True,
    token = HF_TOKEN 
)
FastLanguageModel.for_inference(model)
print("✅ Model Loaded!")

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{request.message}

### Response:
"""
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        outputs = model.generate(**inputs, max_new_tokens=128, use_cache=True)
        response = tokenizer.batch_decode(outputs)[0]
        clean_response = response.split("### Response:")[-1].strip()
        return {"response": clean_response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"status": "Goodnews Ai Pro is running! 🚀"}

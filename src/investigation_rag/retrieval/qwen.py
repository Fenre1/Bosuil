"""Local Qwen3 relevance scoring. No model downloads at inference time."""
import os
from pathlib import Path

MODEL = "Qwen/Qwen3-Reranker-0.6B"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
TASK = "Given an investigation question, retrieve passages containing direct, partial or contradictory evidence relevant to answering it."
PREFIX = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class QwenScorer:
    def __init__(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Qwen reranking requires PyTorch and Transformers.") from exc
        path = Path(os.getenv("BOSUIL_RERANKER_PATH") or Path(__file__).resolve().parents[4] / ".reranker-model")
        if not path.is_dir():
            raise ValueError(f"Set BOSUIL_RERANKER_PATH to the local {MODEL} directory.")
        self.torch = torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=dtype).eval().to(device)
        self.labels = self.tokenizer.convert_tokens_to_ids(["no", "yes"])

    def score(self, query, texts):
        torch = self.torch
        prompts = [f"{PREFIX}<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {text}{SUFFIX}" for text in texts]
        ids = self.tokenizer(prompts, add_special_tokens=False)["input_ids"]
        if any(len(row) > 8192 for row in ids):
            raise ValueError("Qwen reranking supports up to 8192 tokens per pair. Shorten the query or chunks.")
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        result = [0.0] * len(ids)
        with torch.inference_mode():
            while order:
                size = min(16, len(order))
                while size * len(ids[order[size-1]]) > 12288:
                    size -= 1
                batch, order = order[:size], order[size:]
                inputs = self.tokenizer.pad({"input_ids": [ids[i] for i in batch]},
                                            padding=True, return_tensors="pt").to(self.model.device)
                logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits
                values = logits[:, -1, self.labels].float()
                for i, score in zip(batch, (values[:, 1] - values[:, 0]).tolist()):
                    result[i] = score
        return result

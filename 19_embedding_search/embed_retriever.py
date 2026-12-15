from pathlib import Path

import numpy as np
from mlx_embeddings.utils import load

MODEL = "mlx-community/all-MiniLM-L6-v2-4bit"
BATCH = 64


class Embedder:
    """Turns sentences into lists of numbers that capture their meaning."""

    def __init__(self, name=MODEL):
        self.model, self.tokenizer = load(name)

    def embed(self, texts, show_progress=False):
        parts = []
        for start in range(0, len(texts), BATCH):
            batch = texts[start:start + BATCH]
            inputs = self.tokenizer(batch, return_tensors="mlx", padding=True, truncation=True, max_length=128)
            outputs = self.model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
            parts.append(np.array(outputs.text_embeds))  # already length 1, so a dot product is the cosine
            if show_progress and (start // BATCH) % 100 == 0:
                print(f"  embedded {start:,} of {len(texts):,}")
        return np.concatenate(parts).astype(np.float32)


class EmbeddingRetriever:
    """Finds the solved questions closest in meaning to a new question."""

    def __init__(self, examples, cache):
        self.examples = examples
        self.embedder = Embedder()
        cache = Path(cache)
        if cache.exists():
            self.matrix = np.load(cache)
        else:
            print(f"Embedding {len(examples):,} library questions (one-time job) ...")
            self.matrix = self.embedder.embed([e["question"] for e in examples], show_progress=True)
            np.save(cache, self.matrix)
        assert len(self.matrix) == len(examples), "cache does not match the library: delete the .npy file"

    def top(self, question, k):
        """Return the k best matches as (similarity score, example) pairs, best first."""
        q = self.embedder.embed([question])[0]
        scores = self.matrix @ q
        best = np.argsort(-scores)[:k]
        return [(float(scores[i]), self.examples[i]) for i in best]


if __name__ == "__main__":
    sentences = [
        "How many users signed up last month?",
        "Count the customers who registered in the previous month",
        "What is the average salary by department?",
    ]
    vectors = Embedder().embed(sentences)
    print("shape:", vectors.shape)
    print("same meaning, different words:", round(float(vectors[0] @ vectors[1]), 3))
    print("different meaning:            ", round(float(vectors[0] @ vectors[2]), 3))
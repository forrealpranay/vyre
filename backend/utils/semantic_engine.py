# backend/utils/semantic_engine.py
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import chromadb


class VyreSemanticEngine:
    """
    Core semantic engine that handles embeddings, vector storage, and optional LLM reasoning.
    """

    def __init__(self):
        # Initialize local vector DB (Chroma)
        self.client = chromadb.Client()
        self.collection = self.client.create_collection("knowledge")

        # Embedding model — small and fast (free from Hugging Face)
        print("🔹 Loading embedding model: intfloat/e5-small-v2 ...")
        self.embedder = SentenceTransformer("intfloat/e5-small-v2")

        # Try to load a reasoning LLM (optional)
        try:
            print("🔹 Attempting to load Mistral-7B-Instruct (reasoning model)...")
            self.llm = pipeline(
                "text-generation",
                model="mistralai/Mistral-7B-Instruct-v0.2",
                device_map="auto"
            )
            print("✅ Reasoning LLM loaded successfully.")
        except Exception as e:
            self.llm = None
            print(f"⚠️ Skipping LLM reasoning: {e}")

    def add_documents(self, docs):
        """Add text documents to the semantic index."""
        print("📄 Adding documents to vector database...")
        texts = [d["text"] for d in docs]
        embeddings = self.embedder.encode(texts)

        self.collection.add(
            ids=[d["id"] for d in docs],
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=[{"title": d["title"]} for d in docs]
        )
        print(f"✅ Added {len(docs)} documents to semantic collection.")

    def query_related(self, text, n_results=3):
        """Return semantically related documents."""
        emb = self.embedder.encode([text]).tolist()[0]
        results = self.collection.query(query_embeddings=[emb], n_results=n_results)

        related = []
        for meta, doc in zip(results["metadatas"][0], results["documents"][0]):
            related.append({
                "title": meta["title"],
                "snippet": doc[:200] + "..."
            })
        return related

    def summarize_context(self, query_text, related_docs):
        """Summarize how the related docs connect to the query."""
        if not self.llm:
            return "LLM reasoning is disabled (no model loaded)."

        context = " ".join([r["snippet"] for r in related_docs])
        prompt = (
            f"User Query: {query_text}\n\n"
            f"Related Ideas:\n{context}\n\n"
            "Explain how these ideas are conceptually connected in a concise paragraph:"
        )

        result = self.llm(prompt, max_new_tokens=150)
        return result[0]["generated_text"]

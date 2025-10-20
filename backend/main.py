# backend/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from utils.semantic_engine import VyreSemanticEngine

app = FastAPI(
    title="Vyre Backend",
    version="0.1.0",
    description="🧠 Vyre: The Cognitive Web Engine — meaning-aware API."
)

# Initialize Vyre's semantic engine
engine = VyreSemanticEngine()

# Example data corpus
sample_docs = [
    {"id": "1", "title": "AI and Creativity", "text": "Creativity in AI arises from the recombination of learned patterns into new ideas."},
    {"id": "2", "title": "Human Cognition", "text": "Human thought involves connecting abstract concepts through memory and perception."},
    {"id": "3", "title": "Neural Networks", "text": "Neural networks are mathematical representations inspired by the human brain."},
    {"id": "4", "title": "Consciousness Studies", "text": "Consciousness emerges from complex patterns of information integration."},
]
engine.add_documents(sample_docs)


class Query(BaseModel):
    text: str
    summarize: bool = False


@app.get("/")
def root():
    return {"message": "Vyre Semantic Backend is running 🚀"}


@app.post("/related")
def related(query: Query):
    try:
        related_docs = engine.query_related(query.text)
        summary = None

        if query.summarize:
            summary = engine.summarize_context(query.text, related_docs)

        return {"query": query.text, "related": related_docs, "summary": summary}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

import numpy as np

from modules.chatbot import DEMO_RESPONSE_PREFIX, NOT_FOUND, answer_question
from modules.vector_store import RetrievedChunk


class EmptyStore:
    def search(self, query_embedding, top_k):
        return []


class RelevantStore:
    def search(self, query_embedding, top_k):
        return [
            RetrievedChunk(
                text="UI design starts with understanding user needs.",
                source="design-guide.pdf",
                page=3,
                distance=0.2,
            )
        ]


def test_question_without_retrieved_information_is_refused(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    answer = answer_question(
        "When does registration open?",
        EmptyStore(),
        embedding_function=lambda _: np.array([[0.1, 0.2]], dtype=np.float32),
    )

    assert answer.answer == NOT_FOUND
    assert answer.sources == []


def test_demo_mode_returns_retrieved_excerpt_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    answer = answer_question(
        "How does UI design start?",
        RelevantStore(),
        embedding_function=lambda _: np.array([[0.1, 0.2]], dtype=np.float32),
        demo_mode=True,
    )

    assert answer.answer.startswith(DEMO_RESPONSE_PREFIX)
    assert "UI design starts with understanding user needs." in answer.answer
    assert answer.sources[0].source == "design-guide.pdf"
    assert answer.sources[0].page == 3


def test_question_with_only_distant_results_is_refused(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    class DistantStore:
        def search(self, query_embedding, top_k):
            return [
                RetrievedChunk(
                    text="The library closes at six.",
                    source="guide.pdf",
                    page=5,
                    distance=0.9,
                )
            ]

    answer = answer_question(
        "When does registration open?",
        DistantStore(),
        embedding_function=lambda _: np.array([[0.1, 0.2]], dtype=np.float32),
    )

    assert answer.answer == NOT_FOUND
    assert answer.sources == []

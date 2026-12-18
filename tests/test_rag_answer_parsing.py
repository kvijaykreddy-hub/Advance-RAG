from app.models import RetrievedChunk
from app.services import rag_service


def test_generate_extracts_answer_and_model_confidence(monkeypatch):
    monkeypatch.setattr(rag_service, "build_spotlighted_context", lambda _chunks: "context")
    monkeypatch.setattr(rag_service, "build_system_prompt", lambda: "system")
    monkeypatch.setattr(
        rag_service,
        "generate",
        lambda *_args, **_kwargs: {
            "text": (
                '{"answer":"Restart the affected pod.","sources":["runbook.md"],'
                '"confidence":0.83}'
            )
        },
    )

    response = rag_service._generate(
        "How do I recover the pod?",
        [RetrievedChunk(text="context", source="runbook.md", score=0.9)],
    )

    assert response.answer == "Restart the affected pod."
    assert response.confidence == 0.83
    assert response.sources == ["runbook.md"]

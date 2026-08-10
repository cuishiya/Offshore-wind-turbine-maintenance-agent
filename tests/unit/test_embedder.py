from wind_agent.rag import embedder


def test_bge_embedder_loads_local_cache_first(monkeypatch):
    calls = []
    model = object()

    def fake_sentence_transformer(model_name, **kwargs):
        calls.append((model_name, kwargs))
        return model

    monkeypatch.setattr(embedder, "SentenceTransformer", fake_sentence_transformer)

    result = embedder.BgeEmbedder("BAAI/bge-small-zh-v1.5")

    assert result.model is model
    assert calls == [
        (
            "BAAI/bge-small-zh-v1.5",
            {"device": "cpu", "local_files_only": True},
        )
    ]


def test_bge_embedder_downloads_only_after_local_cache_miss(monkeypatch):
    calls = []
    downloaded_model = object()

    def fake_sentence_transformer(model_name, **kwargs):
        calls.append((model_name, kwargs))
        if kwargs.get("local_files_only"):
            raise OSError("model is not present in the local cache")
        return downloaded_model

    monkeypatch.setattr(embedder, "SentenceTransformer", fake_sentence_transformer)

    result = embedder.BgeEmbedder("BAAI/bge-small-zh-v1.5")

    assert result.model is downloaded_model
    assert calls == [
        (
            "BAAI/bge-small-zh-v1.5",
            {"device": "cpu", "local_files_only": True},
        ),
        ("BAAI/bge-small-zh-v1.5", {"device": "cpu"}),
    ]

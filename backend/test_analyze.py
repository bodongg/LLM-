import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def app():
    from main import app

    return app


@pytest.fixture(scope="module")
def ready_client(app):
    # Exercise the configured Hugging Face model through the actual HTTP handler.
    with TestClient(app) as client:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            health = client.get("/health").json()
            if health["status"] == "ready":
                yield client
                return
            assert health["status"] != "error", health
            time.sleep(0.25)
        pytest.fail("Model did not finish loading in 10 minutes.")


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": "", "generated": []},
        {"prompt": "  ", "generated": []},
        {"prompt": "a" * 501, "generated": []},
        {"prompt": "Hello", "generated": ["a"] * 26},
    ],
)
def test_rejects_invalid_input(app, payload):
    response = TestClient(app).post("/analyze", json=payload)
    assert response.status_code == 422


def test_analyze_returns_attention_and_replays_the_picked_token(ready_client):
    prompt = "What is the capital of Japan, and on which island is the city located?"
    first = ready_client.post("/analyze", json={"prompt": prompt, "generated": []})
    assert first.status_code == 200, first.text
    step = first.json()
    assert step["reference"] is None

    question_indices = step["question_token_indices"]
    assert question_indices == sorted(set(question_indices))
    question_tokens = [step["prompt_tokens"][index] for index in question_indices]
    assert "".join(token["display"] for token in question_tokens) == prompt

    probabilities = [token["probability"] for token in step["top_k"]]
    assert len(probabilities) == 4
    assert probabilities == sorted(probabilities, reverse=True)
    assert 0 < sum(probabilities) <= 1.00001
    assert step["picked"] == step["top_k"][0]
    confidence = step["confidence"]
    assert confidence["top_probability"] == probabilities[0]
    assert confidence["low_confidence"] == (probabilities[0] < 0.5)
    assert confidence["entropy"] >= 0

    count = len(step["prompt_tokens"])
    assert set(step["attention"]) == {"1", "2", "last"}
    for layer, row in step["attention"].items():
        matrix = step["attention_by_query"][layer]
        assert len(matrix) == len(row) == count
        assert matrix[-1] == row
        for position, weights in enumerate(matrix):
            assert len(weights) == count
            assert sum(weights) == pytest.approx(1, abs=1e-5)
            assert weights[position + 1 :] == [0] * (count - position - 1)

    second = ready_client.post(
        "/analyze", json={"prompt": prompt, "generated": [step["picked"]["text"]]}
    )
    assert second.status_code == 200, second.text
    assert second.json()["generated_tokens"][0]["id"] == step["picked"]["id"]
    assert len(second.json()["attention"]["last"]) == count + 1
    assert second.json()["question_token_indices"] == question_indices


def test_rejects_a_question_with_too_many_tokens(ready_client):
    response = ready_client.post(
        "/analyze", json={"prompt": "🦕" * 300, "generated": []}
    )
    assert response.status_code == 422
    assert "256 tokens" in response.json()["detail"]


def test_rejects_unknown_vocabulary_token(ready_client):
    response = ready_client.post(
        "/analyze", json={"prompt": "Hello", "generated": ["invalid-token-🦕"]}
    )
    assert response.status_code == 422


def test_short_answer_stops_after_cpp_inventor(ready_client):
    if ready_client.get("/health").json()["model"] != "Qwen/Qwen2.5-0.5B-Instruct":
        pytest.skip("Checks the local preview model.")

    generated = []
    for _ in range(25):
        response = ready_client.post("/analyze", json={
            "prompt": "who invented c++?",
            "generated": generated,
            "single_sentence": True,
        })
        assert response.status_code == 200, response.text
        step = response.json()
        if step["answer_complete"] or step["is_end"]:
            break
        generated.append(step["picked"]["text"])

    assert step["answer_complete"]
    assert "Bjarne Stroustrup" in step["response_text"]
    assert step["response_text"].endswith(".")
    assert ". " not in step["response_text"]
    assert len(generated) < 24


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("who is the vocalist of metallica?", "James Hetfield"),
        ("Who is Metallica's lead singer?", "James Hetfield"),
        ("Who is Metallica's drummer?", "Lars Ulrich"),
    ],
)
def test_qwen_uses_verified_band_roles(ready_client, prompt, expected):
    if ready_client.get("/health").json()["model"] != "Qwen/Qwen2.5-0.5B-Instruct":
        pytest.skip("Checks the local preview model.")

    generated = []
    for _ in range(25):
        response = ready_client.post("/analyze", json={"prompt": prompt, "generated": generated})
        assert response.status_code == 200, response.text
        step = response.json()
        if step["is_end"]:
            break
        generated.append(step["picked"]["text"])

    assert step["reference"]["url"] == "https://www.metallica.com/history/"
    assert expected in step["response_text"]

from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from main import app


def test_lookup_reports_missing_evidence(monkeypatch):
    import main

    monkeypatch.setattr(app.state, "status", "ready", raising=False)
    monkeypatch.setattr(app.state, "model", SimpleNamespace(tokenizer=SimpleNamespace(chat_template="chat")), raising=False)
    monkeypatch.setattr(main, "find_source", lambda _: None)
    response = TestClient(app).post("/sources", json={"prompt": "Who is the CEO of Facebook?"})
    assert response.status_code == 404
    assert "couldn’t find a source passage" in response.json()["detail"]


def test_retrieval_prefers_a_passage_that_states_the_role():
    from retrieval import find_source

    def wikipedia(request):
        if request.url.path.endswith("/search/page"):
            return httpx.Response(200, json={"pages": [
                {"key": "Facebook", "title": "Facebook"},
                {"key": "Mark_Zuckerberg", "title": "Mark Zuckerberg"},
            ]})
        page = request.url.path.rsplit("/", 1)[-1]
        extracts = {
            "Facebook": "Facebook is a social network founded by Mark Zuckerberg.",
            "Mark_Zuckerberg": (
                "Mark Zuckerberg co-founded Facebook and its parent company Meta Platforms. "
                "He is the chief executive officer of Meta."
            ),
        }
        return httpx.Response(200, json={"extract": extracts[page]})

    with httpx.Client(transport=httpx.MockTransport(wikipedia)) as client:
        source = find_source("Who is the CEO of Facebook?", client)

    assert source is not None
    assert source.title == "Mark Zuckerberg"
    assert source.url == "https://en.wikipedia.org/wiki/Mark_Zuckerberg"
    assert "chief executive officer of Meta" in source.passage


def test_current_role_lookup_rejects_historical_or_unrelated_roles():
    from retrieval import select_passage

    for extract in [
        "Alice was the CEO of Facebook from 2001 to 2004.",
        "Mark Zuckerberg founded Facebook. Jane Doe is the CEO of an unrelated company.",
    ]:
        assert select_passage("Facebook", extract, {"facebook", "ceo"}, capital=None, current_ceo=True) is None


def test_invent_question_finds_founder_evidence():
    from retrieval import find_source

    def wikipedia(request):
        if request.url.path.endswith("/search/page"):
            return httpx.Response(200, json={"pages": [
                {"key": "Other_company", "title": "Other company"},
                {"key": "Reid_Hoffman", "title": "Reid Hoffman"},
            ]})
        key = request.url.path.rsplit("/", 1)[-1]
        extracts = {
            "linkedin": "LinkedIn is a professional network.",
            "Other_company": "The company was founded by Jane Doe. It has a LinkedIn page.",
            "Reid_Hoffman": "Reid Hoffman is an entrepreneur. Hoffman is a co-founder of LinkedIn.",
        }
        return httpx.Response(200, json={"extract": extracts[key]})

    with httpx.Client(transport=httpx.MockTransport(wikipedia)) as client:
        source = find_source("who invent linkedin?", client)

    assert source is not None
    assert source.title == "Reid Hoffman"
    assert "co-founder of LinkedIn" in source.passage


def test_building_question_uses_roles_from_the_full_article():
    from retrieval import find_source

    def wikipedia(request):
        if request.url.path.endswith("/summary/burj_khalifa"):
            return httpx.Response(200, json={
                "title": "Burj Khalifa",
                "extract": "The Burj Khalifa is a skyscraper in Dubai.",
            })
        if request.url.path.endswith("/page/Burj_Khalifa/html"):
            return httpx.Response(200, text=(
                "<p>The tower’s architecture and engineering were performed by SOM, "
                "with Adrian Smith as chief architect.<sup>[1]</sup></p>"
                "<p>The primary contractor was Samsung C&amp;T, together with BESIX and Arabtec.</p>"
            ))
        return httpx.Response(200, json={"pages": []})

    with httpx.Client(transport=httpx.MockTransport(wikipedia)) as client:
        source = find_source("who make the burj khalifa?", client)
        built = find_source("who built the burj khalifa?", client)

    assert source is not None and built is not None
    assert source.passage == "Chief architect: Adrian Smith. Primary contractor: Samsung C&T."
    assert built.passage == "Primary contractor: Samsung C&T."


def test_dated_nobel_question_uses_the_official_category_and_year():
    from retrieval import find_source

    def official_api(request):
        assert request.url.host == "api.nobelprize.org"
        assert request.url.params["nobelPrizeYear"] == "2026"
        assert request.url.params["nobelPrizeCategory"] == "phy"
        return httpx.Response(200, json={"nobelPrizes": [
            {"awardYear": "2025", "category": {"en": "Physics"},
             "laureates": [{"knownName": {"en": "Wrong year"}}]},
            {"awardYear": "2026", "category": {"en": "Physics"},
             "laureates": [{"knownName": {"en": "Francis Halzen"}}]},
        ]})

    with httpx.Client(transport=httpx.MockTransport(official_api)) as client:
        source = find_source("who won the nobel prize 2026 in physics?", client)

    assert source is not None
    assert source.url == "https://www.nobelprize.org/prizes/physics/2026/summary/"
    assert "Francis Halzen" in source.passage
    assert "Wrong year" not in source.passage


def test_honorific_lookup_requires_the_requested_scope():
    from retrieval import find_source

    def wikipedia(request):
        if request.url.path.endswith("/search/page"):
            assert '"father of theoretical computer science"' in request.url.params["q"]
            return httpx.Response(200, json={"pages": [
                {"title": "Example Mathematician", "key": "Example_Mathematician"},
                {"title": "Alan Turing", "key": "Alan_Turing"},
            ]})
        if request.url.path.endswith("/Example_Mathematician"):
            return httpx.Response(200, json={
                "extract": "Example Mathematician is called the father of computer science in Exampleland.",
            })
        return httpx.Response(200, json={
            "extract": "Alan Turing is widely regarded as the father of theoretical computer science.",
        })

    with httpx.Client(transport=httpx.MockTransport(wikipedia)) as client:
        source = find_source("Who is the father of computer science?", client)

    assert source is not None
    assert source.title == "Alan Turing"


def test_author_lookup_finds_the_book_series_reference():
    from retrieval import find_source

    def wikipedia(request):
        assert "/page/summary/" in request.url.path
        return httpx.Response(200, json={
            "title": "Harry Potter",
            "extract": "Harry Potter is a series of seven children's fantasy novels written by British author J. K. Rowling.",
        })

    with httpx.Client(transport=httpx.MockTransport(wikipedia)) as client:
        source = find_source("Who wrote the harry potter?", client)

    assert source is not None
    assert "J. K. Rowling" in source.passage


def test_maker_lookup_finds_founder_from_biography_or_article():
    from retrieval import find_source

    def wikipedia(request):
        if request.url.path.endswith("/search/page"):
            assert request.url.params["q"] == "who founded adidas?"
            return httpx.Response(200, json={"pages": [{"title": "Adolf Dassler", "key": "Adolf_Dassler"}]})
        if request.url.path.endswith("/summary/Adolf_Dassler"):
            extract = 'Adolf "Adi" Dassler was a German businessman who founded the sportswear company Adidas.'
            return httpx.Response(200, json={"title": "Adolf Dassler", "extract": extract})
        return httpx.Response(200, json={"title": "Adidas", "extract": "Adidas AG is a sportswear company."})

    with httpx.Client(transport=httpx.MockTransport(wikipedia)) as client:
        source = find_source("Who make adidas?", client)
        assert source and source.title == "Adolf Dassler"

    def article_only(request):
        if request.url.path.endswith("/search/page"):
            return httpx.Response(200, json={"pages": []})
        if request.url.path.endswith("/html"):
            return httpx.Response(200, text="<p>Adidas was founded by Adolf Dassler in 1949.</p>")
        return httpx.Response(200, json={"title": "Adidas", "extract": "Adidas AG is a sportswear company."})

    with httpx.Client(transport=httpx.MockTransport(article_only)) as client:
        source = find_source("Who founded Adidas?", client)
        assert source and source.passage == "Adidas was founded by Adolf Dassler in 1949."


def test_web_fallback_checks_the_year_in_the_evidence(monkeypatch):
    from retrieval import find_source

    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test-key")

    def providers(request):
        if request.url.host == "en.wikipedia.org":
            return httpx.Response(200, json={"pages": []})
        assert request.url.host == "api.search.brave.com"
        assert request.headers["X-Subscription-Token"] == "test-key"
        assert request.url.params["q"] == "Who won the 2026 Example Cup?"
        return httpx.Response(200, json={"web": {"results": [
            {"title": "2026 Example Cup", "url": "https://example.org/2025",
             "description": "The 2025 Example Cup was won by the Tigers."},
            {"title": "Example Cup results", "url": "https://example.org/2026",
             "description": "The <strong>2026 Example Cup</strong> was won by the Owls."},
        ]}})

    with httpx.Client(transport=httpx.MockTransport(providers)) as client:
        source = find_source("Who won the 2026 Example Cup?", client)

    assert source is not None
    assert source.url == "https://example.org/2026"
    assert source.passage == "The 2026 Example Cup was won by the Owls."

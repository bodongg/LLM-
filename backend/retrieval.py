import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from html import unescape
from html.parser import HTMLParser
from urllib.parse import quote, urlsplit

import httpx

WIKIPEDIA = "https://en.wikipedia.org"
USER_AGENT = "LLMVisualizer/1.0 (local educational visualizer; https://localhost:3000)"
QUESTION_WORDS = set(
    "a an and answer are as at be briefly by can could did do does for from give how i in is it just "
    "me name of on only or please tell than that the their this to was were what when where "
    "which who why will with would you current currently".split()
)


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    passage: str
    related: tuple["Source", ...] = ()


class LookupUnavailable(Exception):
    pass


NOBEL_CATEGORIES = {
    "Physics": ("phy", "physics", "physics"),
    "Chemistry": ("che", "chemistry", "chemistry"),
    "Physiology or Medicine": ("med", "medicine", "medicine|physiology"),
    "Literature": ("lit", "literature", "literature"),
    "Peace": ("pea", "peace", "peace"),
    "Economic Sciences": ("eco", "economic-sciences", "economic sciences|economics"),
}


def nobel_winner_question(question: str) -> tuple[str, str] | None:
    if not re.search(r"\bnobel\b", question, re.IGNORECASE) or not re.match(r"\s*who\b", question, re.IGNORECASE):
        return None
    if not re.search(r"\b(?:won|wins?|award(?:ed)?|receiv(?:ed|es)|winner|laureate)\b", question, re.IGNORECASE):
        return None
    years = re.findall(r"\b[12]\d{3}\b", question)
    categories = [
        label for label, (_, _, aliases) in NOBEL_CATEGORIES.items()
        if re.search(rf"\b(?:{aliases})\b", question, re.IGNORECASE)
    ]
    return (categories[0], years[0]) if len(years) == len(categories) == 1 else None


def nobel_source(client: httpx.Client, category: str, year: str) -> Source | None:
    code, slug, _ = NOBEL_CATEGORIES[category]
    try:
        response = client.get(
            "https://api.nobelprize.org/2.1/nobelPrizes",
            params={"nobelPrizeYear": year, "nobelPrizeCategory": code},
        )
        response.raise_for_status()
        records = response.json()["nobelPrizes"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise LookupUnavailable from error

    for record in records:
        if record.get("awardYear") != year or record.get("category", {}).get("en") != category:
            continue
        names = [
            (laureate.get("knownName") or laureate.get("orgName") or laureate.get("fullName") or {}).get("en")
            for laureate in record.get("laureates", [])
        ]
        if names and all(names):
            return Source(
                f"NobelPrize.org · {year} {category}",
                f"https://www.nobelprize.org/prizes/{slug}/{year}/summary/",
                f"Official {year} laureates in {category}: {', '.join(names)}.",
            )
    return None


def terms(text: str) -> set[str]:
    text = text.casefold().replace("chief executive officer", "ceo")
    text = re.sub(r"\b(?:lead singer|lead vocals|vocalist)\b", "vocalist", text)
    text = re.sub(r"\bextinctions?\b", "extinct", text)
    words = re.findall(r"\b[^\W_]+(?:\+\+|#)?", text)
    return {
        word.removesuffix("s") if len(word) > 4 else word
        for word in words
        if word not in QUESTION_WORDS and word != "s"
    }


def creation_question(question: str) -> tuple[str, str] | None:
    match = re.fullmatch(
        r"\s*who\s+(?:(?:is|was)\s+(?:the\s+)?(?:co[- ]?)?"
        r"(?P<noun>founder|creator|inventor|architect|designer|builder|contractor|author|writer)\s+of\s+"
        r"|(?:co[- ]?)?(?P<verb>invent(?:s|ed)?|found(?:s|ed)?|creat(?:e|es|ed)|develop(?:s|ed)?"
        r"|design(?:s|ed)?|build(?:s)?|built|construct(?:s|ed)?|makes?|made|wrote|writes?)\s+)"
        r"(?:the\s+)?(?P<subject>[^?]+?)\s*\??\s*",
        question,
        re.IGNORECASE,
    )
    if not match:
        return None
    word = (match["noun"] or match["verb"]).casefold()
    role = "creator"
    if word.startswith(("build", "built", "construct", "contractor")):
        role = "builder"
    elif word.startswith(("design", "architect")):
        role = "designer"
    elif word in {"make", "makes", "made"}:
        role = "maker"
    elif word in {"author", "writer", "wrote", "write", "writes"}:
        role = "writer"
    return match["subject"].strip().rstrip(".!"), role


class ArticleParagraphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paragraphs: list[str] = []
        self.current: list[str] | None = None
        self.in_sup = False

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.current = []
        elif tag == "sup":
            self.in_sup = True

    def handle_data(self, data):
        if self.current is not None and not self.in_sup:
            self.current.append(data)

    def handle_endtag(self, tag):
        if tag == "p" and self.current is not None:
            self.paragraphs.append(" ".join("".join(self.current).split()))
            self.current = None
        elif tag == "sup":
            self.in_sup = False


def article_paragraphs(client: httpx.Client, title: str) -> list[str]:
    key = quote(title.replace(" ", "_"), safe="")
    article = ArticleParagraphs()
    try:
        with client.stream("GET", WIKIPEDIA + "/w/rest.php/v1/page/" + key + "/html") as response:
            response.raise_for_status()
            length = 0
            for chunk in response.iter_text():
                length += len(chunk)
                if length > 1_500_000:
                    break
                article.feed(chunk)
                if len(article.paragraphs) >= 24:
                    break
    except httpx.HTTPError:
        return []
    return article.paragraphs[:24]


def building_source(title: str, role: str, paragraphs: list[str]) -> Source | None:
    key = quote(title.replace(" ", "_"), safe="")
    sentences = [
        sentence for paragraph in paragraphs
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", paragraph)
        if 0 < len(sentence) <= 260
    ]
    entity = r"(?:the\s+)?" + re.escape(title)
    structure = rf"(?:{entity}|the (?:tower|building|skyscraper|bridge|structure))\b"
    architect = next((
        sentence for sentence in sentences
        if re.search(rf"^{structure}.*\b(?:chief|lead) architect\b", sentence, re.IGNORECASE)
    ), None)
    if architect is None:
        architect = next((
            sentence for sentence in sentences
            if re.search(rf"^{structure}.*\bdesigned by\b", sentence, re.IGNORECASE)
        ), None)
    contractor = next((
        sentence for sentence in sentences
        if re.search(
            rf"^(?:the (?:main|primary|general) contractor (?:was|is)\b|{structure}.*\b(?:built|constructed) by\b)",
            sentence, re.IGNORECASE,
        )
    ), None)

    # Keep the named role and omit nearby names that answer a different question.
    if architect:
        name = re.search(
            r"\bwith ([^,;]{1,80}?) as (?:the )?(?:chief|lead) architect\b", architect, re.IGNORECASE,
        )
        if name:
            architect = f"Chief architect: {name[1]}."
    if contractor:
        name = re.match(
            r"The (?:main|primary|general) contractor (?:was|is) ([^,;]{1,80}?)(?=[,;]|\.?$)",
            contractor, re.IGNORECASE,
        )
        if name:
            contractor = f"Primary contractor: {name[1]}."

    evidence = {
        "designer": [architect], "builder": [contractor], "maker": [architect, contractor],
    }[role]
    passage = " ".join(sentence for sentence in evidence if sentence)
    return Source(title, WIKIPEDIA + "/wiki/" + key, passage) if passage else None


def creator_relation(subject: str, kind: str):
    entity = r"(?<!\w)" + re.escape(subject) + r"(?![\w'’])"
    verbs, roles = {
        "creator": ("invented|created|founded|developed|designed", "inventor|creator|founder|developer"),
        "designer": ("designed", "architect|designer"),
        "builder": ("built|constructed", "builder|contractor"),
        "writer": ("wrote|written|authored", "author|writer"),
        "maker": ("invented|created|founded|developed|designed|built|constructed", "creator|inventor|architect|contractor|founder"),
    }[kind]
    verb = rf"\b(?:co[- ]?)?(?:{verbs})"
    role = rf"\b(?:co[- ]?)?(?:{roles})(?: and [^.!?;]{{1,45}})?"
    subject_name = rf"(?:the\s+)?(?:(?:[\w-]+\s+){{0,3}}(?:company|brand|corporation)\s+)?{entity}"
    return re.compile(
        rf"{verb}\s+{subject_name}|{role}\s+of\s+{subject_name}"
        rf"|{entity}(?:\s+(?:is|was|were|has)\b|,)[^.!?;]{{0,80}}{verb}\s+by\b",
        re.IGNORECASE,
    )


def select_passage(
    title: str, extract: str, required: set[str], *, capital: str | None, current_ceo: bool,
    creator: str | None = None, creator_kind="creator", dated=False, honorific: re.Pattern | None = None,
):
    if not extract.strip():
        return None
    title_terms = terms(title)
    # Preserve initials such as J. K. Rowling inside a source sentence.
    sentences = re.split(r"(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z0-9])", " ".join(extract.split()))
    relation = creator_relation(creator, creator_kind) if creator else None
    best = None
    for start in range(len(sentences)):
        for end in range(start + 1, min(start + 3, len(sentences)) + 1):
            window = sentences[start:end]
            passage = " ".join(window)
            if len(passage) > 530:
                break
            matches = terms(passage)
            if not required <= matches | title_terms:
                continue
            if capital and not re.search(capital, passage, re.IGNORECASE):
                continue
            if honorific and not honorific.search(passage):
                continue
            if relation and not any(relation.search(sentence) for sentence in window):
                continue
            if dated and not re.search(
                r"\b(?:\d{3,4}(?:\s*(?:BC|BCE|AD|CE))?|\d+(?:\.\d+)?\s+(?:thousand|million|billion)\s+years)\b",
                passage, re.IGNORECASE,
            ):
                continue
            if current_ceo:
                subject = required - {"ceo"}
                states_current_role = any(
                    "ceo" in terms(sentence)
                    and re.search(r"\b(?:is|serves as)\b", sentence, re.IGNORECASE)
                    and not re.search(r"\b(?:former|previous|until)\b", sentence, re.IGNORECASE)
                    and (
                        subject <= terms(sentence)
                        or (index > 0 and re.match(r"(?:He|She|They)\b", sentence)
                            and subject <= terms(window[index - 1]))
                    )
                    for index, sentence in enumerate(window)
                )
                if not states_current_role:
                    continue
            score = (len(required & matches), -len(passage))
            if best is None or score > best[0]:
                best = score, passage
    return best


def search_web(client: httpx.Client, question: str, select) -> Source | None:
    key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
    if not key:
        return None
    try:
        response = client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": key},
            params={"q": question, "count": 8, "search_lang": "en", "extra_snippets": "true"},
            follow_redirects=False,
        )
        response.raise_for_status()
        results = (response.json().get("web") or {}).get("results") or []
    except (httpx.HTTPError, ValueError) as error:
        raise LookupUnavailable from error

    years = set(re.findall(r"\b[12]\d{3}\b", question))
    primary = None
    for result in results:
        url = result.get("url") or ""
        try:
            address = urlsplit(url)
        except ValueError:
            continue
        if address.scheme != "https" or not address.hostname or address.username:
            continue
        if address.hostname == "en.wikipedia.org":
            continue  # The direct Wikipedia lookup already ran.
        if primary and address.hostname.removeprefix("www.") == urlsplit(primary.url).hostname.removeprefix("www."):
            continue
        title = unescape(result.get("title") or "") or address.hostname
        for snippet in [result.get("description") or "", *(result.get("extra_snippets") or [])]:
            passage = unescape(re.sub(r"<[^>]*>", "", snippet))
            match = select(title, passage)
            if match and years <= set(re.findall(r"\b[12]\d{3}\b", match[1])):
                source = Source(title, url, match[1])
                if primary is None:
                    primary = source
                    break
                if primary.passage != source.passage and len(primary.passage) + len(source.passage) <= 530:
                    return replace(primary, related=(source,))
    return primary


def find_source(question: str, client: httpx.Client | None = None) -> Source | None:
    if client is None:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=7, follow_redirects=True) as connection:
            return find_source(question, connection)

    award = nobel_winner_question(question)
    if award:
        return nobel_source(client, *award)

    creation = creation_question(question)
    creator, kind = creation if creation else (None, "creator")
    required = terms(creator or question)
    if not required:
        return None

    capital_question = re.match(
        r"\s*what\s+is\s+(?:the\s+)?capital(?: city)?\s+of\s+([^?]+)", question, re.IGNORECASE
    )
    query = f"who founded {creator}?" if creator and kind in {"creator", "maker"} else question
    capital = None
    honorific = None
    honorific_question = re.fullmatch(
        r"\s*who\s+(?:is|was)\s+(?:the\s+)?(father|mother)\s+of\s+([^?\"\r\n]+?)\s*\??\s*",
        question, re.IGNORECASE,
    )
    if honorific_question:
        role, subject = (" ".join(part.lower().split()) for part in honorific_question.groups())
        phrases = [f"{role} of {subject}"]
        if subject == "computer science":
            phrases.append(f"{role} of theoretical computer science")
        query = " OR ".join(f'"{phrase}"' for phrase in phrases)
        alternatives = "|".join(re.escape(phrase) for phrase in phrases)
        # A title limited to a country or region does not establish a general title.
        honorific = re.compile(rf"\b(?:{alternatives})(?=[.!?,;]|$| and\b)", re.IGNORECASE)
    dated = bool(re.match(r"\s*when\b", question, re.IGNORECASE))
    extinction = re.match(r"\s*when did (.+?) (?:become|go) extinct\s*\??\s*$", question, re.IGNORECASE)
    if extinction:
        query = f"{extinction[1]} extinction event"
        required = terms(extinction[1]) | {"extinct"}
    if capital_question:
        place = capital_question[1].strip()
        query = f'"capital of {place}"'
        capital = r"\bcapital(?: city)?(?: and [^.!?]{1,40})? of " + re.escape(place) + r"\b"
        required.discard("city")
    current_ceo = "ceo" in required and bool(re.search(r"\b(?:is|current(?:ly)?)\b", question, re.IGNORECASE))

    def select(title, passage):
        return select_passage(
            title, passage, required, capital=capital, current_ceo=current_ceo,
            creator=creator, creator_kind=kind, dated=dated, honorific=honorific,
        )

    def read_summary(page):
        key = quote(page["key"], safe="")
        try:
            response = client.get(WIKIPEDIA + "/api/rest_v1/page/summary/" + key)
            response.raise_for_status()
            summary = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        if summary.get("type") == "disambiguation":
            return page["title"], key, ""
        return summary.get("title", page["title"]), key, summary.get("extract") or ""

    full_article = None
    if creator:
        article = read_summary({"title": creator, "key": creator.replace(" ", "_")})
        if not article and creator.title() != creator:
            article = read_summary({"title": creator, "key": creator.title().replace(" ", "_")})
        if article:
            title, key, extract = article
            is_structure = re.search(r"\b(?:skyscraper|building|bridge|tower|stadium|dam|monument)\b", extract.split(". ", 1)[0], re.IGNORECASE)
            exact_title = title.casefold() == creator.casefold() and bool(extract)
            if exact_title and is_structure and kind in {"maker", "designer", "builder"}:
                full_article = title, key, article_paragraphs(client, title)
                source = building_source(title, kind, full_article[2])
                if source:
                    return source
            elif exact_title:
                # Save the exact entity for a deeper lookup if no summary answers the question.
                full_article = title, key, None
            match = select(title, extract)
            if match:
                return Source(title, WIKIPEDIA + "/wiki/" + key, match[1])

    try:
        response = client.get(
            WIKIPEDIA + "/w/rest.php/v1/search/page",
            params={"q": query, "limit": 10},
        )
        response.raise_for_status()
        pages = response.json()["pages"]
    except (httpx.HTTPError, ValueError, KeyError) as error:
        source = search_web(client, question, select)
        if source:
            return source
        raise LookupUnavailable from error

    with ThreadPoolExecutor(max_workers=3) as pool:
        summaries = list(pool.map(read_summary, pages))
    if pages and not any(summaries):
        source = search_web(client, question, select)
        if source:
            return source
        raise LookupUnavailable

    best = None
    for rank, summary in enumerate(summaries):
        if summary is None:
            continue
        title, key, extract = summary
        match = select(title, extract)
        if match:
            (coverage, length), passage = match
            score = (coverage, -rank, length)
            if best is None or score > best[0]:
                best = score, Source(title, WIKIPEDIA + "/wiki/" + key, passage)
    if best:
        return best[1]
    if full_article:
        title, key, paragraphs = full_article
        if paragraphs is None:
            paragraphs = article_paragraphs(client, title)
        for paragraph in paragraphs:
            match = select(title, paragraph)
            if match:
                return Source(title, WIKIPEDIA + "/wiki/" + key, match[1])
    return search_web(client, question, select)

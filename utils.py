"""
utils.py
--------
Shared text-cleaning utilities used by both train.py and app.py.
Keeping this in one place guarantees the app preprocesses text
EXACTLY the same way the model was trained on (very common bug source).
"""

import re
import string

# Small, dependency-free stopword list (avoids needing nltk.download at runtime)
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because
been before being below between both but by can't cannot could couldn't did
didn't do does doesn't doing don't down during each few for from further had
hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it
it's its itself let's me more most mustn't my myself no nor not of off on once
only or other ought our ours ourselves out over own same shan't she she'd
she'll she's should shouldn't so some such than that that's the their theirs
them themselves then there there's these they they'd they'll they're they've
this those through to too under until up very was wasn't we we'd we'll we're
we've were weren't what what's when when's where where's which while who
who's whom why why's with won't would wouldn't you you'd you'll you're you've
your yours yourself yourselves
""".split())


URL_PATTERN = re.compile(r"^\s*https?://\S+\s*$", re.IGNORECASE)


def is_url(text: str) -> bool:
    """True if the input is (essentially) just a single URL and nothing else."""
    return bool(text) and bool(URL_PATTERN.match(text.strip()))


def fetch_article_text(url: str, timeout: int = 10):
    """
    Fetch a news article page and extract its title + body text.

    Returns a dict: {"ok": bool, "title": str, "text": str, "error": str|None}

    Strategy (best-effort, no external NLP libs required):
      1. Download the HTML with a normal browser User-Agent (many news sites
         block requests with no/blank UA).
      2. Prefer <article> tag content if present.
      3. Otherwise, fall back to collecting all <p> tags on the page.
      4. Pull the title from <meta property="og:title"> or <title>.
      5. Strip script/style/nav/footer/ad boilerplate before extracting text.
    """
    import requests
    from bs4 import BeautifulSoup

    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0 Safari/537.36"),
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
    except Exception as e:
        return {"ok": False, "title": "", "text": "", "error": f"Could not fetch the URL: {e}"}

    try:
        soup = BeautifulSoup(resp.text, "lxml")
    except Exception:
        soup = BeautifulSoup(resp.text, "html.parser")

    # Remove boilerplate / non-article elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()

    # Title: prefer og:title, then <title>
    title = ""
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()

    # Body: prefer <article>, fall back to all <p> tags
    article_tag = soup.find("article")
    if article_tag:
        paragraphs = article_tag.find_all("p")
    else:
        paragraphs = soup.find_all("p")

    seen = set()
    body_parts = []
    for p in paragraphs:
        t = p.get_text(" ", strip=True)
        if len(t) < 25:            # skip short boilerplate lines (captions, "Read more", etc.)
            continue
        if t in seen:               # skip duplicate paragraphs
            continue
        seen.add(t)
        body_parts.append(t)

    body_text = " ".join(body_parts)

    # Cap length to keep TF-IDF/UI snappy on very long pages
    max_chars = 8000
    if len(body_text) > max_chars:
        body_text = body_text[:max_chars]

    if not body_text.strip():
        return {"ok": False, "title": title, "text": "",
                "error": "Fetched the page but couldn't find readable article text on it "
                         "(the site may render content with JavaScript, or block scraping)."}

    return {"ok": True, "title": title, "text": body_text, "error": None}


def clean_text(text: str) -> str:
    """
    Normalize raw article text for TF-IDF:
      - lowercase
      - strip URLs, HTML tags, emails
      - remove punctuation/digits
      - collapse whitespace
      - drop stopwords
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"<.*?>", " ", text)                       # HTML tags
    text = re.sub(r"\S+@\S+", " ", text)                     # emails
    text = re.sub(r"[^a-z\s]", " ", text)                     # keep letters only
    text = re.sub(r"\s+", " ", text).strip()

    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)

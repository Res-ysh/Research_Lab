"""Retrieve and organize Crossref metadata."""
from collections import Counter
from datetime import datetime, timezone
import json
import re
import time
import math
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def parse_works(payload):
    records = []
    retrieved = datetime.now(timezone.utc).isoformat()
    for item in payload.get("message", {}).get("items", []):
        doi = item.get("DOI", "")
        titles = item.get("title") or []
        dates = (item.get("published") or {}).get("date-parts") or [[]]
        authors = [" ".join(filter(None, [a.get("given"), a.get("family")]))
                   for a in item.get("author", [])]
        records.append({"title": titles[0] if titles else "", "doi": doi,
                        "url": "https://doi.org/" + doi if doi else item.get("URL", ""),
                        "year": dates[0][0] if dates[0] else None,
                        "authors": ", ".join(authors), "type": item.get("type", ""),
                        "abstract": item.get("abstract", ""),
                        "references": [r["DOI"].lower() for r in item.get("reference", []) if r.get("DOI")],
                        "retrieved_utc": retrieved})
    return records


def search(query, limit=20):
    if not query.strip() or not 1 <= limit <= 50:
        raise ValueError("Enter a query and a limit between 1 and 50.")
    url = "https://api.crossref.org/works?" + urlencode({"query.bibliographic": query, "rows": limit})
    request = Request(url, headers={"User-Agent": "ResearchIntelligenceLab/0.1"})
    with urlopen(request, timeout=20) as response:
        return parse_works(json.load(response))


def themes(records):
    """Count title words as a preliminary theme aid."""
    stop = set("the and for with from into of in on a an to by is as at or using study analysis".split())
    words = (w.lower() for r in records for w in re.findall(r"[A-Za-z]{4,}", r["title"]))
    return Counter(w for w in words if w not in stop).most_common(12)


def topic_clusters(records, k=3):
    """Group titles by word overlap using average linkage."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    if len(records) < 2:
        return [1] * len(records)
    if not 1 <= k <= len(records):
        raise ValueError("Choose a cluster count within the result count.")
    words = [set(re.findall(r"[a-z]{4,}", r["title"].lower())) for r in records]
    distances = [[0.0 if i == j else 1 - len(a & b) / max(1, len(a | b))
                  for j, b in enumerate(words)] for i, a in enumerate(words)]
    tree = linkage(squareform(distances), method="average")
    return fcluster(tree, t=k, criterion="maxclust").tolist()


def citation_edges(records):
    """Return only references connecting records in the retrieved collection."""
    ids = {r["doi"].lower() for r in records if r["doi"]}
    return [(r["doi"].lower(), target) for r in records if r["doi"]
            for target in r["references"] if target in ids]


def search_many(query, limit=1000, progress=None):
    """Retrieve up to 1,000 Crossref records in modest pages."""
    if not query.strip() or not 1 <= limit <= 1000:
        raise ValueError("Enter a query and a limit from 1 to 1,000.")
    records, seen = [], set()
    offset = 0
    while offset < limit:
        size = min(100, limit - offset)
        params = {"query.bibliographic": query, "rows": size, "offset": offset,
                  "select": "DOI,title,author,published,type,abstract,reference,URL"}
        request = Request("https://api.crossref.org/works?" + urlencode(params),
                          headers={"User-Agent": "ResearchIntelligenceLab/0.2"})
        with urlopen(request, timeout=30) as response:
            payload = json.load(response)
        items = payload.get("message", {}).get("items", [])
        for record in parse_works(payload):
            key = record["doi"].lower() or record["url"] or record["title"]
            if key and key not in seen:
                records.append(record)
                seen.add(key)
        offset += size
        if progress:
            progress(min(offset / limit, 1.0))
        if len(items) < size:
            break
        if offset < limit:
            time.sleep(1)
    return records


def web_positions(records):
    """Stable 3D positions grouped by a frequent title term."""
    common = [word for word, _ in themes(records)]
    groups = {}
    for i, record in enumerate(records):
        words = set(re.findall(r"[a-z]{4,}", record["title"].lower()))
        group = next((w for w in common if w in words), "other")
        groups.setdefault(group, []).append(i)
    positions = [None] * len(records)
    for g, (name, indices) in enumerate(groups.items()):
        angle = 2 * math.pi * g / max(1, len(groups))
        center = (3*math.cos(angle), 3*math.sin(angle), (g % 3 - 1)*1.5)
        for j, index in enumerate(indices):
            theta = j * 2.399963229728653
            z = 1 - 2 * (j + 0.5) / len(indices)
            radius = math.sqrt(max(0, 1-z*z))
            positions[index] = (center[0] + radius*math.cos(theta),
                                center[1] + radius*math.sin(theta), center[2] + z)
    return positions

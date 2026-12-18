from ril.literature import topic_clusters, citation_edges


def test_topics_and_links():
    records = [{"title": "Plant growth", "doi": "a", "references": ["b"]},
               {"title": "Plant water", "doi": "b", "references": []}]
    assert len(topic_clusters(records, 2)) == 2
    assert citation_edges(records) == [("a", "b")]

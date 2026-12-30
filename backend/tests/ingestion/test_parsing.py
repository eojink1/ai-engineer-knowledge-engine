from app.domain import article_excerpt
from app.ingestion.parsing import (
    clean_html,
    entry_datetime,
    html_listing_entries,
    matches_config,
    parse_article_page,
)
from tests.factories import make_source


def test_feed_filtering_uses_title_and_body() -> None:
    config = make_source(include_terms=["agent", "inference"])

    assert matches_config(config, {"title": "New inference runtime", "summary": ""})
    assert not matches_config(config, {"title": "Cloud billing update", "summary": ""})


def test_feed_filtering_uses_term_boundaries() -> None:
    config = make_source(include_terms=["ai"])

    assert matches_config(config, {"title": "New AI model", "summary": ""})
    assert not matches_config(
        config,
        {"title": "Patch release available", "summary": ""},
    )


def test_html_listing_adapter_deduplicates_and_resolves_links() -> None:
    config = make_source(
        feed_url="https://example.com/news",
        link_pattern=r"^/news/[^/]+$",
    )
    html = """
    <main>
      <a href="/news/model-release">Jul 21, 2026 New model release</a>
      <a href="/news/model-release">Duplicate card</a>
      <a href="/company">Company page</a>
    </main>
    """

    entries = html_listing_entries(config, html)

    assert entries == [
        {
            "title": "Jul 21, 2026 New model release",
            "link": "https://example.com/news/model-release",
            "summary": "Jul 21, 2026 New model release",
            "published": "Jul 21, 2026",
        }
    ]


def test_source_filter_can_skip_quote_and_event_posts() -> None:
    config = make_source(exclude_title_prefixes=["Quoting"], exclude_tags=["events"])

    assert not matches_config(
        config, {"title": "Quoting an agent engineer", "summary": "Useful details"}
    )
    assert not matches_config(
        config,
        {"title": "Agent engineering meetup", "tags": [{"term": "events"}]},
    )
    assert matches_config(config, {"title": "Building reliable coding agents"})


def test_html_entry_date_parser_supports_listing_and_iso_dates() -> None:

    assert entry_datetime({"published": "Jul 21, 2026"}).isoformat() == "2026-07-21T00:00:00"
    assert (
        entry_datetime({"published": "2026-07-21T08:15:41-07:00"}).isoformat()
        == "2026-07-21T15:15:41"
    )
    assert entry_datetime({}) is None


def test_excerpt_is_derived_from_body_after_title() -> None:
    assert article_excerpt("Title", "Title\n\nBody   text here.") == "Body text here."
    assert article_excerpt("Title only", "Title only") == "Title only"
    long_excerpt = article_excerpt("T", "T\n\n" + "word " * 200)
    assert long_excerpt == article_excerpt("T", "T\n\n" + "word " * 300)
    assert len(long_excerpt) <= 422
    assert long_excerpt.endswith("...")


def test_clean_html_keeps_paragraphs_lists_and_code() -> None:
    html = """
    <h2>Setup</h2><p>First <a href="/x">paragraph</a>.</p><p>Second paragraph.</p>
    <ul><li>Rate limits apply</li><li>Admins set limits</li></ul>
    <pre><code>print("hi")</code></pre><img src="a.png" alt="diagram">
    """

    text = clean_html(html)

    assert text.split("\n\n")[:3] == ["## Setup", "First paragraph.", "Second paragraph."]
    assert "* Rate limits apply\n* Admins set limits" in text
    assert '```\nprint("hi")\n```' in text
    assert "](" not in text and "diagram" not in text


def test_article_date_ignores_footer_copyright_year() -> None:
    # Letta's footer always shows the current year; htmldate used it to reject the real
    # publish date and returned January 1 of that year.
    html = """
    <html><head><meta property="article:published_time" content="2025-12-16"></head>
    <body><article><h1>Post</h1><p>Body text.</p></article>
    <footer><span>© 2026 Letta</span></footer></body></html>
    """

    entry = parse_article_page(make_source(content_selector="article"), {}, html, "https://example.com/post")

    assert entry["published"] == "2025-12-16"

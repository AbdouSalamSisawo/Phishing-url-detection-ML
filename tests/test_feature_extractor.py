"""Contract of the vendored feature extractor (feature schema 2.0.0)."""
import socket

import pytest

from threatlens_features.feature_extractor import (FEATURE_DESCRIPTIONS, FEATURE_NAMES, FEATURE_SCHEMA_VERSION,
                                                   URLValidationError, canonical_feature_url, extract_features,
                                                   feature_vector, normalise_url_for_dedup, parse_url)

URLS = [
    "https://example.com",
    "http://login-secure-update.example/account/verify.php?id=1234&next=http://x.test",
    "https://docs.example.org/guide/intro.html",
    "http://192.0.2.10/admin/login",
    "https://sub.domain.example.co.uk/a/b/c?q=1#frag",
]


def test_schema_version_and_size():
    assert FEATURE_SCHEMA_VERSION == "2.0.0"
    assert len(FEATURE_NAMES) == 57
    assert len(set(FEATURE_NAMES)) == 57


def test_every_feature_is_documented():
    assert set(FEATURE_DESCRIPTIONS) == set(FEATURE_NAMES)


@pytest.mark.parametrize("url", URLS)
def test_vector_matches_names_and_is_numeric(url):
    feats = extract_features(url)
    assert tuple(feats) == tuple(FEATURE_NAMES)
    vec = feature_vector(url)
    assert len(vec) == 57 and all(isinstance(v, float) for v in vec)


# ---- RQ6: meaning-preserving edits must not change the features -------------------------------

def _toggle_www(url: str) -> str:
    scheme, rest = url.split("://", 1)
    return f"{scheme}://{rest[4:]}" if rest.startswith("www.") else f"{scheme}://www.{rest}"


def _upper_host(url: str) -> str:
    scheme, rest = url.split("://", 1)
    host, sep, tail = rest.partition("/")
    return f"{scheme}://{host.upper()}{sep}{tail}"


@pytest.mark.parametrize("url", [u for u in URLS if not u.split("://")[1].startswith("192.")])
@pytest.mark.parametrize("edit", [_toggle_www, _upper_host], ids=["toggle-www", "upper-case-host"])
def test_canonical_features_ignore_meaning_preserving_edits(url, edit):
    assert extract_features(edit(url)) == extract_features(url)


@pytest.mark.parametrize("home", ["https://example.com", "http://shop.example.net"])
def test_trailing_slash_on_home_page_is_ignored(home):
    assert extract_features(home) == extract_features(home + "/")


def test_raw_features_do_see_www_which_is_why_canonicalisation_exists():
    url = "https://example.com/news"
    assert extract_features("https://www.example.com/news", canonicalize=False) != extract_features(url, canonicalize=False)


def test_canonical_url_keeps_path_query_and_userinfo_verbatim():
    assert canonical_feature_url("HTTPS://WWW.Example.COM/Path?Q=A#F") == "https://example.com/Path?Q=A#F"
    assert canonical_feature_url("http://user:pw@WWW.example.com") == "http://user:pw@example.com/"
    # "www." alone is not stripped when no real domain would remain
    assert canonical_feature_url("http://www.com/") == "http://www.com/"


def test_dedup_normalisation():
    assert normalise_url_for_dedup("HTTP://Example.com/a/") == normalise_url_for_dedup("http://example.com/a")


def test_registrable_domain_under_two_part_suffix():
    assert parse_url("https://a.b.shop.example.co.uk/").registrable_domain == "example.co.uk"


@pytest.mark.parametrize("bad", ["", "   ", "http://", "http://exa\x00mple.com", 12345, "http://example.com:99999/"])
def test_malformed_input_raises(bad):
    with pytest.raises(URLValidationError):
        extract_features(bad)


def test_extraction_never_touches_the_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("feature extraction attempted a network call")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    for url in URLS:
        extract_features(url)

import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _synthetic_urls(n: int, seed: int = 0) -> tuple[list[str], list[int]]:
    """Small, clearly synthetic corpus (reserved .test / .example names) for fixture models.

    No real phishing URLs are needed: the tests check mechanics (exactness, invariance),
    not detection quality.
    """
    rng = random.Random(seed)
    words = ["news", "shop", "docs", "blog", "help", "about", "store", "maps", "mail", "learn"]
    lure = ["login", "verify", "secure", "account", "update", "banking", "confirm", "signin"]
    urls, labels = [], []
    for i in range(n):
        if i % 2 == 0:
            host = f"{'www.' if rng.random() < 0.6 else ''}{rng.choice(words)}{rng.randint(1, 9)}.example"
            path = "/".join(rng.choice(words) for _ in range(rng.randint(0, 2)))
            urls.append(f"https://{host}/{path}")
            labels.append(0)
        else:
            host = f"{rng.choice(lure)}-{rng.randint(100, 99999)}.{rng.choice(['test', 'example'])}"
            path = "/".join(rng.choice(lure) for _ in range(rng.randint(1, 4)))
            query = f"?id={rng.randint(10**5, 10**9)}&session={rng.randint(1, 999)}" if rng.random() < 0.5 else ""
            urls.append(f"http://{host}/{path}.php{query}")
            labels.append(1)
    return urls, labels


@pytest.fixture(scope="session")
def synthetic_corpus():
    return _synthetic_urls(240)

"""The one search backend for every model: search_tools.wikipedia_search (from the code root, read-only),
rate-limited to one live request per BENCH_SEARCH_GAP seconds (default 6.5), inside search_tools.CachedSearch so a
query is fetched once. The cache file can be shared by several processes of this bench, so writes merge under a
file lock.

    from gated_search import search      # search(query, n=5) -> list of {"title", "url", "snippet"}

Also usable as run.py's ``--search bench/gated_search.py:search``.

The benchmark in BENCHMARKS.md ran with a machine-wide version of the same gate; the cache it filled is not
distributed (it is Wikipedia text), so a rerun fetches live results, which may differ from the ones the models saw.
"""
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

CODE_ROOT = str(Path(__file__).resolve().parent.parent)
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)
import search_tools  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("BENCH_SEARCH_CACHE", HERE / "searchcache" / "wiki.json"))
LOCK = str(CACHE) + ".lock"
GAP = float(os.environ.get("BENCH_SEARCH_GAP", "6.5"))
SEARCH_TOOLS_SHA = hashlib.sha256(Path(search_tools.__file__).read_bytes()).hexdigest()[:16]


def gated(fn):
    """At most one call per GAP seconds across processes (a timestamp file under a lock next to the cache)."""
    stamp = Path(str(CACHE) + ".gate")

    def wrapped(*a, **k):
        with open(str(stamp) + ".lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                last = float(stamp.read_text())
            except (OSError, ValueError):
                last = 0.0
            wait = last + GAP - time.time()
            if wait > 0:
                time.sleep(wait)
            stamp.write_text(str(time.time()))
        return fn(*a, **k)
    return wrapped


class SharedCachedSearch(search_tools.CachedSearch):
    """CachedSearch whose writes re-read the file and merge under a lock (several bench processes share it)."""

    def __call__(self, query, n=5):
        key = str(query).strip()
        if key not in self.data:
            self._reload()
        if key in self.data:
            self.hits += 1
            return self.data[key]
        self.misses += 1
        res = self.fn(query, n)
        with open(LOCK, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            self._reload()
            self.data[key] = res
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=0))
            tmp.replace(self.path)
        return res

    def _reload(self):
        if self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text()))
            except ValueError:
                pass


def _retrying(query, n=5):
    """wikipedia_search with up to 4 attempts on network errors (each attempt passes the gate again)."""
    g = gated(search_tools.wikipedia_search)
    for attempt in range(4):
        try:
            return g(query, n)
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                (HERE / "logs").mkdir(exist_ok=True)
                with open(HERE / "logs" / "search-errors.log", "a") as f:
                    f.write(f"{time.strftime('%H:%M:%S')} {query!r}: {e}\n")
                raise
            time.sleep(10 * (attempt + 1))


CACHE.parent.mkdir(parents=True, exist_ok=True)
_search = SharedCachedSearch(_retrying, CACHE)


def search(query, n=5):
    return _search(query, n)


if __name__ == "__main__":       # prefetch: python gated_search.py items.jsonl [...] (searches each question text)
    qs = []
    for f in sys.argv[1:]:
        for line in open(f):
            d = json.loads(line)
            qs.append(d["messages"][0]["content"])
    for i, q in enumerate(qs):
        r = search(q)
        print(i, len(r), q[:60], flush=True)

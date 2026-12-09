"""Live Feed parsing: only [Hiring] posts are kept and the tag is removed (no network needed)."""
import sys
import types

from src.inference import live_feed


class _Resp:
    def raise_for_status(self):
        pass

    def json(self):
        mk = lambda t, s: {"data": {"title": t, "selftext": s, "permalink": "/r/forhire/x", "created_utc": 1765000000}}
        return {"data": {"children": [mk("[Hiring] Remote data entry - $40/hr", "Message me on Telegram"),
                                      mk("[For Hire] Python developer", "Hire me"),
                                      mk("[HIRING] Logo designer", "Paid project")]}}


def test_fetch_keeps_only_hiring(monkeypatch):
    fake = types.SimpleNamespace(get=lambda *a, **k: _Resp())
    monkeypatch.setitem(sys.modules, "requests", fake)
    posts = live_feed.fetch_posts(limit=10)
    assert [p["title"] for p in posts] == ["Remote data entry - $40/hr", "Logo designer"]
    assert posts[0]["url"].startswith("https://www.reddit.com/r/forhire")

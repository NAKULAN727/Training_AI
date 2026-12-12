"""Live web search retrieval service for the Research Agent."""

from __future__ import annotations

import html
import re
import urllib.parse
from typing import Dict, List

import httpx


class ResearchService:
    """Performs live web lookups via DuckDuckGo HTML and Wikipedia API."""

    @staticmethod
    def _clean_html(raw: str) -> str:
        text = re.sub(r"<[^>]+>", " ", raw)
        return re.sub(r"\s+", " ", html.unescape(text)).strip()

    async def search_web(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        """Query live web search engines and return structured source snippets."""
        results: List[Dict[str, str]] = []
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            )
        }

        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=headers) as client:
            # 1. DuckDuckGo HTML endpoint
            try:
                resp = await client.post(
                    "https://html.duckduckgo.com/html/",
                    data={"q": query},
                )
                if resp.status_code == 200:
                    blocks = re.findall(
                        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>[\s\S]*?'
                        r'<a[^>]*class="result__snippet"[^>]*>([\s\S]*?)</a>',
                        resp.text,
                    )
                    for raw_url, raw_title, raw_snippet in blocks[:max_results]:
                        parsed = urllib.parse.urlparse(raw_url)
                        qs = urllib.parse.parse_qs(parsed.query)
                        clean_url = qs.get("uddg", [raw_url])[0]
                        results.append(
                            {
                                "title": self._clean_html(raw_title),
                                "url": clean_url,
                                "snippet": self._clean_html(raw_snippet),
                                "source": "web",
                            }
                        )
            except Exception:  # noqa: BLE001
                pass

            # 2. Wikipedia search API fallback/supplement
            if len(results) < max_results:
                try:
                    wiki_resp = await client.get(
                        "https://en.wikipedia.org/w/api.php",
                        params={
                            "action": "query",
                            "list": "search",
                            "srsearch": query,
                            "srlimit": max_results - len(results),
                            "format": "json",
                        },
                    )
                    if wiki_resp.status_code == 200:
                        items = wiki_resp.json().get("query", {}).get("search", [])
                        for item in items:
                            title = item.get("title", "")
                            slug = urllib.parse.quote(title.replace(" ", "_"))
                            results.append(
                                {
                                    "title": title,
                                    "url": f"https://en.wikipedia.org/wiki/{slug}",
                                    "snippet": self._clean_html(item.get("snippet", "")),
                                    "source": "wikipedia",
                                }
                            )
                except Exception:  # noqa: BLE001
                    pass

        return results[:max_results]

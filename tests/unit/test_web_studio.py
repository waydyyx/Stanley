"""Tests unitaires du Studio Design Web sandboxé."""

from __future__ import annotations

import asyncio
import json
import zipfile
import io

import pytest

from stanley.skills import SkillStore
from stanley.web_studio import WebStudio, WebStudioError, audit_html


class _FakeReply:
    def __init__(self, text: str) -> None:
        self.text = text


def test_audit_html_scoring():
    good = (
        '<!doctype html><html lang="fr"><head><title>Demo</title>'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '</head><body><main><img src="a.png" alt="aperçu"></main></body></html>'
    )
    assert audit_html(good, "main { display: grid; }")["score"] == 100
    bad = "<html><body><img src='x.png'></body></html>"
    res = audit_html(bad)
    assert res["score"] < 50
    assert len(res["warnings"]) >= 4


def test_web_studio_generate_rollback_zip_and_traversal(tmp_path):
    skills = SkillStore(tmp_path / "skills")
    calls = [0]

    async def fake_llm(messages, **kwargs):
        calls[0] += 1
        color = "#111" if calls[0] == 1 else "#222"
        return _FakeReply(
            json.dumps(
                {
                    "name": "Mon Portfolio",
                    "summary": f"v{calls[0]}",
                    "files": {
                        "index.html": (
                            '<!doctype html><html lang="fr"><head><title>Portfolio</title>'
                            '<meta name="viewport" content="width=device-width,initial-scale=1">'
                            '<link rel="stylesheet" href="styles.css"></head>'
                            '<body><main><h1>Bonjour</h1></main></body></html>'
                        ),
                        "styles.css": f"body {{ background: {color}; display: flex; }}",
                    },
                }
            )
        )

    studio = WebStudio(tmp_path / "web", llm_chat=fake_llm, skill_store=skills)
    p1 = asyncio.run(studio.generate_or_improve("Crée un portfolio sombre", slug="portfolio"))
    assert p1["audit"]["score"] == 100
    assert p1["versions"] == 0

    p2 = asyncio.run(studio.generate_or_improve("Éclaircis le fond", slug="portfolio"))
    assert p2["versions"] == 1
    assert "#222" in (tmp_path / "web" / "portfolio" / "styles.css").read_text(encoding="utf-8")

    rolled = studio.rollback_project("portfolio")
    assert rolled["versions"] == 0
    assert "#111" in (tmp_path / "web" / "portfolio" / "styles.css").read_text(encoding="utf-8")

    blob = studio.export_zip_bytes("portfolio")
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        assert "index.html" in zf.namelist()
        assert "styles.css" in zf.namelist()

    with pytest.raises(WebStudioError):
        studio.resolve_preview_file("portfolio", "../../secret.txt")

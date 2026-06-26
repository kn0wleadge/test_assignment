"""I6 — end-to-end pipeline run through the real composition root.

WB HTTP is mocked with respx; LLM and CRM run in mock mode. Proves the whole
chain (collect -> classify -> persist -> CRM tasks) works offline.
"""

import json

import httpx
import respx

from src.config import Settings
from src.main import run


def _wb_page(count: int) -> dict:
    products = [
        {
            "id": i,
            "name": f"Phone {i}",
            "sizes": [{"price": {"product": i * 5000 * 100}}],  # i*5000 RUB
        }
        for i in range(1, count + 1)
    ]
    return {"data": {"products": products}}


@respx.mock
async def test_end_to_end_demo_run(tmp_path):
    respx.get(url__startswith="https://search.wb.ru").mock(
        return_value=httpx.Response(200, json=_wb_page(30))
    )
    settings = Settings(
        demo_mode=True,
        demo_target=20,
        mock_llm=True,
        mock_crm=True,
        data_dir=str(tmp_path),
        category_query="смартфоны",
        wb_page_size=100,
    )

    result = await run(settings)

    # collected exactly the demo target and classified all of them
    assert len(result.products) == 20
    assert all(p.segment is not None for p in result.products)

    # exactly two CRM tasks, both created in mock mode
    assert len(result.crm_results) == 2
    assert all(r.ok for r in result.crm_results)

    # artifacts persisted
    enriched = json.loads((tmp_path / "enriched_products.json").read_text(encoding="utf-8"))
    assert len(enriched) == 20
    assert {p["segment"] for p in enriched} == {"Эконом", "Стандарт", "Премиум"}
    assert (tmp_path / "report.txt").exists()

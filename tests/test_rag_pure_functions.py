"""核心 RAG 确定性纯函数离线单元测试（无需外部服务、GPU 或 API Key）。"""

from __future__ import annotations

import pytest
from conftest import load_target_module

bge_mod = load_target_module("processor.import_processor.nodes.node_bge_embedding")
search_mod = load_target_module("processor.query_processor.nodes.node_search_embedding")
rerank_mod = load_target_module("processor.query_processor.nodes.node_rerank")
output_mod = load_target_module("processor.query_processor.nodes.node_answer_output")


class TestCleanTextForEmbedding:
    def test_strips_image_url_keeps_caption(self) -> None:
        raw = "请勿触摸高温区域。\n![高温警示图：需冷却后操作](http://example.local:9000/bucket/abc123.jpg)"
        cleaned = bge_mod.clean_text_for_embedding(raw)
        assert "http://" not in cleaned
        assert "abc123.jpg" not in cleaned
        assert "高温警示图：需冷却后操作" in cleaned
        assert "请勿触摸高温区域。" in cleaned

    def test_strips_markdown_links_and_bare_urls(self) -> None:
        raw = "详情见 [官方手册](https://example.com/manual) 或 https://example.com/faq 。"
        cleaned = bge_mod.clean_text_for_embedding(raw)
        assert "https://" not in cleaned
        assert "官方手册" in cleaned

    def test_drops_ocr_garbled_tokens(self) -> None:
        raw = "设备使用温度范围为 10~35°C\n儎⑟ഴḽ䆜઀ᛞ 正常条款内容"
        cleaned = bge_mod.clean_text_for_embedding(raw)
        assert "10~35°C" in cleaned
        assert "正常条款内容" in cleaned
        assert "⑟ഴḽ" not in cleaned

    def test_empty_and_all_garbled_fallback(self) -> None:
        assert bge_mod.clean_text_for_embedding("") == ""
        garbled = "⑟ഴḽ઀ᛞ"
        assert bge_mod.clean_text_for_embedding(garbled) == garbled


class TestStripItemNamesFromQuery:
    def test_removes_colon_prefix(self) -> None:
        out = search_mod.strip_item_names_from_query(
            "HAK 180烫金机：设备电源规格是什么？",
            ["兄弟HAK 180烫金机"],
        )
        assert "hak" not in out.lower()
        assert "电源规格" in out

    def test_removes_chinese_brand_boundary_without_leftover(self) -> None:
        out = search_mod.strip_item_names_from_query(
            "兄弟HAK 180烫金机的使用环境温湿度要求是什么？",
            ["兄弟HAK 180烫金机"],
        )
        assert "hak" not in out.lower()
        assert "温湿度要求" in out

    def test_keeps_query_for_multi_entity_comparison(self) -> None:
        q = "对比 RS-12 万用表 和 HAK180 烫金机 的电源要求"
        assert search_mod.strip_item_names_from_query(q, ["RS-12 万用表", "HAK180 烫金机"]) == q

    def test_fallback_when_cleaned_too_short(self) -> None:
        q = "HAK 180烫金机？"
        assert search_mod.strip_item_names_from_query(q, ["兄弟HAK 180烫金机"]) == q


class TestRerankCliffAndParentAggregation:
    def test_web_branch_drops_all_below_min_score(self) -> None:
        web_docs = [{"chunk_id": "w1", "score": 0.42}, {"chunk_id": "w2", "score": 0.15}]
        kept, dropped, reason = rerank_mod._dynamic_cliff_filter(
            web_docs,
            min_topk=0,
            max_topk=2,
            min_score=0.50,
        )
        assert kept == []
        assert len(dropped) == 2
        assert "门槛" in reason

    def test_milvus_branch_respects_min_topk_and_cliff(self) -> None:
        docs = [
            {"chunk_id": "m1", "score": 0.99},
            {"chunk_id": "m2", "score": 0.92},
            {"chunk_id": "m3", "score": 0.12},
            {"chunk_id": "m4", "score": 0.01},
        ]
        kept, dropped, _ = rerank_mod._dynamic_cliff_filter(
            docs,
            min_topk=2,
            max_topk=3,
            min_score=0.05,
        )
        assert [d["chunk_id"] for d in kept] == ["m1", "m2"]
        assert [d["chunk_id"] for d in dropped] == ["m3", "m4"]

    def test_milvus_branch_keeps_min_topk_even_on_sharp_drop(self) -> None:
        docs = [
            {"chunk_id": "m1", "score": 0.98},
            {"chunk_id": "m2", "score": 0.20},
        ]
        kept, dropped, _ = rerank_mod._dynamic_cliff_filter(
            docs,
            min_topk=2,
            max_topk=3,
            min_score=0.05,
        )
        assert [d["chunk_id"] for d in kept] == ["m1", "m2"]
        assert dropped == []

    def test_aggregate_by_parent_max_pooling_and_legacy_compat(self) -> None:
        children = [
            {"chunk_id": "c1", "parent_chunk_id": "p1", "score": 0.95},
            {"chunk_id": "c2", "parent_chunk_id": "p1", "score": 0.72},
            {"chunk_id": "c3", "parent_chunk_id": "", "score": 0.65},
            {"chunk_id": "c4", "parent_chunk_id": "p2", "score": 0.60},
        ]
        deduped, dup_dropped = rerank_mod._aggregate_milvus_by_parent(children)
        assert [d["chunk_id"] for d in deduped] == ["c1", "c3", "c4"]
        assert deduped[0]["hit_children"] == 2
        assert [d["chunk_id"] for d in dup_dropped] == ["c2"]


class TestAnswerImageCleaningAndSources:
    def test_removes_placeholder_and_empty_image_block_when_no_valid_urls(self) -> None:
        raw = "请使用 AC 220V-240V 供电。\n\n【图片】\n<图片URL1>\n<图片URL2>"
        assert output_mod.clean_answer_image_block(raw, []) == "请使用 AC 220V-240V 供电。"

    def test_keeps_only_whitelisted_urls_and_deduplicates(self) -> None:
        valid_url = "https://cdn.example.com/img/warn.jpg"
        hallucinated = "https://evil.example.com/fake.jpg"
        raw = (
            "高温部件请勿触摸 <图片URL1>。\n\n【图片】\n"
            f"<{valid_url}>\n{valid_url}\n{hallucinated}\n"
        )
        cleaned = output_mod.clean_answer_image_block(raw, [valid_url])
        assert "<图片URL1>" not in cleaned
        assert hallucinated not in cleaned
        assert cleaned == f"高温部件请勿触摸 。\n\n【图片】\n{valid_url}"

    def test_extract_sources_dedups_and_normalizes(self) -> None:
        docs = [
            {
                "type": "milvus",
                "file_title": "hak180产品安全手册",
                "title": "设备",
                "item_name": "兄弟HAK 180烫金机",
                "score": 0.9976123,
                "url": "",
            },
            # 重复来源应去重
            {
                "type": "milvus",
                "file_title": "hak180产品安全手册",
                "title": "设备",
                "item_name": "兄弟HAK 180烫金机",
                "score": 0.85,
                "url": "",
            },
            {
                "type": "web",
                "title": "官方规格页",
                "score": "invalid",
                "url": "https://example.com/spec",
            },
            "not-a-dict",
        ]
        sources = output_mod.extract_sources(docs)
        assert len(sources) == 2
        assert sources[0] == {
            "index": 1,
            "type": "local",
            "file_title": "hak180产品安全手册",
            "title": "设备",
            "item_name": "兄弟HAK 180烫金机",
            "score": 0.9976,
            "url": "",
        }
        assert sources[1]["index"] == 2
        assert sources[1]["type"] == "web"
        assert sources[1]["score"] == pytest.approx(0.0)
        assert sources[1]["url"] == "https://example.com/spec"

    def test_extract_sources_handles_empty_input(self) -> None:
        assert output_mod.extract_sources(None) == []
        assert output_mod.extract_sources([]) == []

"""
M4 举证包测试：时间戳链聚合
"""
from __future__ import annotations

import json
import tempfile
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.evidence_packer import (
    TimestampNode,
    TimestampChain,
    EvidencePack,
    AuditLogQuery,
    EvidencePacker,
    generate_evidence_pack,
    verify_evidence_pack,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_audit_records():
    """样例审计记录"""
    base_time = datetime(2026, 6, 3, 10, 0, 0)
    return [
        {
            "timestamp": (base_time).isoformat(),
            "event_type": "EMBED",
            "report_id": "RPT001",
            "report_type": "CT",
            "dept": "放射科",
            "ai_service_id": "CTBrain_Pneumonia",
            "action": "水印嵌入",
            "result": "success",
            "user_id": "user001",
            "rule_id": "rul_0001",
            "watermark_type": "strong",
            "extra": {"file_size": 1024},
        },
        {
            "timestamp": (base_time + timedelta(minutes=5)).isoformat(),
            "event_type": "DETECT",
            "report_id": "RPT001",
            "report_type": "CT",
            "dept": "放射科",
            "ai_service_id": "CTBrain_Pneumonia",
            "action": "水印检测",
            "result": "success",
            "user_id": "user002",
            "watermark_type": "strong",
            "extra": {},
        },
        {
            "timestamp": (base_time + timedelta(minutes=10)).isoformat(),
            "event_type": "CONFIRM",
            "report_id": "RPT001",
            "report_type": "CT",
            "dept": "放射科",
            "ai_service_id": "CTBrain_Pneumonia",
            "action": "医生确认",
            "result": "confirmed",
            "user_id": "dr001",
            "extra": {},
        },
        {
            "timestamp": (base_time + timedelta(minutes=30)).isoformat(),
            "event_type": "EMBED",
            "report_id": "RPT002",
            "report_type": "MRI",
            "dept": "放射科",
            "ai_service_id": "MRI_Liver_Nodule",
            "action": "水印嵌入",
            "result": "success",
            "user_id": "user001",
            "rule_id": "rul_0002",
            "watermark_type": "weak",
            "extra": {},
        },
    ]


@pytest.fixture
def temp_log_dir(sample_audit_records):
    """创建临时日志目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_dir = Path(tmpdir) / "logs"
        log_dir.mkdir()

        # 写入日志文件
        log_file = log_dir / "audit_20260603.jsonl"
        with open(log_file, 'w', encoding='utf-8') as f:
            for record in sample_audit_records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

        yield log_dir


# =============================================================================
# TimestampNode Tests
# =============================================================================

class TestTimestampNode:
    def test_to_dict(self):
        node = TimestampNode(
            timestamp="2026-06-03T10:00:00",
            event_type="EMBED",
            report_id="RPT001",
            report_type="CT",
            dept="放射科",
            ai_service_id="CTBrain",
            action="水印嵌入",
            result="success",
        )
        d = node.to_dict()
        assert d["timestamp"] == "2026-06-03T10:00:00"
        assert d["event_type"] == "EMBED"
        assert d["report_id"] == "RPT001"

    def test_from_dict(self):
        data = {
            "timestamp": "2026-06-03T10:00:00",
            "event_type": "EMBED",
            "report_id": "RPT001",
        }
        node = TimestampNode.from_dict(data)
        assert node.timestamp == "2026-06-03T10:00:00"
        assert node.event_type == "EMBED"
        assert node.report_id == "RPT001"


# =============================================================================
# TimestampChain Tests
# =============================================================================

class TestTimestampChain:
    def test_add_node_sorting(self):
        """添加节点后应保持时间顺序"""
        chain = TimestampChain(chain_id="chn_001", report_id="RPT001")

        node1 = TimestampNode(
            timestamp="2026-06-03T10:10:00",
            event_type="CONFIRM",
        )
        node2 = TimestampNode(
            timestamp="2026-06-03T10:00:00",
            event_type="EMBED",
        )
        node3 = TimestampNode(
            timestamp="2026-06-03T10:05:00",
            event_type="DETECT",
        )

        chain.add_node(node1)
        chain.add_node(node2)
        chain.add_node(node3)

        assert chain.nodes[0].timestamp == "2026-06-03T10:00:00"
        assert chain.nodes[1].timestamp == "2026-06-03T10:05:00"
        assert chain.nodes[2].timestamp == "2026-06-03T10:10:00"

    def test_detect_gaps_no_gap(self):
        """无断链情况"""
        chain = TimestampChain(chain_id="chn_001", report_id="RPT001")

        chain.add_node(TimestampNode(
            timestamp="2026-06-03T10:00:00",
            event_type="EMBED",
        ))
        chain.add_node(TimestampNode(
            timestamp="2026-06-03T10:10:00",
            event_type="DETECT",
        ))
        chain.add_node(TimestampNode(
            timestamp="2026-06-03T10:20:00",
            event_type="CONFIRM",
        ))

        gaps = chain.detect_gaps(max_gap_minutes=30)
        assert len(gaps) == 0
        assert chain.is_complete(max_gap_minutes=30) is True

    def test_detect_gaps_with_gap(self):
        """有断链情况"""
        chain = TimestampChain(chain_id="chn_001", report_id="RPT001")

        chain.add_node(TimestampNode(
            timestamp="2026-06-03T10:00:00",
            event_type="EMBED",
        ))
        chain.add_node(TimestampNode(
            timestamp="2026-06-03T10:10:00",
            event_type="DETECT",
        ))
        # 这里有超过30分钟的间隔
        chain.add_node(TimestampNode(
            timestamp="2026-06-03T11:00:00",
            event_type="CONFIRM",
        ))

        gaps = chain.detect_gaps(max_gap_minutes=30)
        assert len(gaps) == 1
        assert gaps[0]["gap_minutes"] == 50.0

    def test_signature_and_verify(self):
        """签名与验证"""
        chain = TimestampChain(chain_id="chn_001", report_id="RPT001")
        chain.add_node(TimestampNode(
            timestamp="2026-06-03T10:00:00",
            event_type="EMBED",
            action="水印嵌入",
        ))

        secret_key = "test-secret-key"
        chain.sign(secret_key)

        assert chain.signature is not None
        assert chain.signature_time is not None
        assert chain.verify_signature(secret_key) is True
        assert chain.verify_signature("wrong-key") is False

    def test_serialization(self):
        """序列化和反序列化"""
        chain = TimestampChain(chain_id="chn_001", report_id="RPT001")
        chain.add_node(TimestampNode(
            timestamp="2026-06-03T10:00:00",
            event_type="EMBED",
        ))

        d = chain.to_dict()
        restored = TimestampChain.from_dict(d)

        assert restored.chain_id == "chn_001"
        assert restored.report_id == "RPT001"
        assert len(restored.nodes) == 1

    def test_chain_without_report_id(self):
        """无报告ID的时间戳链"""
        chain = TimestampChain(chain_id="chn_001")
        assert chain.report_id is None

        chain.add_node(TimestampNode(
            timestamp="2026-06-03T10:00:00",
            event_type="SYSTEM",
        ))
        assert len(chain.nodes) == 1


# =============================================================================
# EvidencePack Tests
# =============================================================================

class TestEvidencePack:
    def test_add_chain(self):
        """添加时间戳链"""
        pack = EvidencePack(
            pack_id="evp_001",
            dept="放射科",
            start_time="2026-06-03T00:00:00",
            end_time="2026-06-03T23:59:59",
        )

        chain = TimestampChain(chain_id="chn_001", report_id="RPT001")
        chain.add_node(TimestampNode(
            timestamp="2026-06-03T10:00:00",
            event_type="EMBED",
        ))

        pack.add_chain(chain)

        assert len(pack.chains) == 1
        assert pack.get_chain("chn_001") is not None

    def test_detect_all_gaps(self):
        """检测所有链的断链"""
        pack = EvidencePack(
            pack_id="evp_001",
            dept="放射科",
            start_time="2026-06-03T00:00:00",
            end_time="2026-06-03T23:59:59",
        )

        # 链1：无断链
        chain1 = TimestampChain(chain_id="chn_001", report_id="RPT001")
        chain1.add_node(TimestampNode(timestamp="2026-06-03T10:00:00", event_type="EMBED"))
        chain1.add_node(TimestampNode(timestamp="2026-06-03T10:10:00", event_type="DETECT"))

        # 链2：有断链
        chain2 = TimestampChain(chain_id="chn_002", report_id="RPT002")
        chain2.add_node(TimestampNode(timestamp="2026-06-03T10:00:00", event_type="EMBED"))
        chain2.add_node(TimestampNode(timestamp="2026-06-03T11:00:00", event_type="CONFIRM"))

        pack.add_chain(chain1)
        pack.add_chain(chain2)

        gap_report = pack.detect_all_gaps(max_gap_minutes=30)
        assert "chn_002" in gap_report
        assert len(gap_report["chn_002"]) == 1

    def test_is_complete(self):
        """判断完整性"""
        pack = EvidencePack(
            pack_id="evp_001",
            dept="放射科",
            start_time="2026-06-03T00:00:00",
            end_time="2026-06-03T23:59:59",
        )

        # 完整链
        chain1 = TimestampChain(chain_id="chn_001", report_id="RPT001")
        chain1.add_node(TimestampNode(timestamp="2026-06-03T10:00:00", event_type="EMBED"))
        chain1.add_node(TimestampNode(timestamp="2026-06-03T10:10:00", event_type="DETECT"))

        # 不完整链
        chain2 = TimestampChain(chain_id="chn_002", report_id="RPT002")
        chain2.add_node(TimestampNode(timestamp="2026-06-03T10:00:00", event_type="EMBED"))
        chain2.add_node(TimestampNode(timestamp="2026-06-03T11:00:00", event_type="CONFIRM"))

        pack.add_chain(chain1)
        pack.add_chain(chain2)

        assert pack.is_complete(max_gap_minutes=30) is False


# =============================================================================
# AuditLogQuery Tests
# =============================================================================

class TestAuditLogQuery:
    def test_query_by_time_range(self, temp_log_dir):
        """按时间范围查询"""
        query = AuditLogQuery(log_dir=temp_log_dir)

        records = query.query(
            start_time="2026-06-03T10:00:00",
            end_time="2026-06-03T10:30:00",
        )

        # 4条记录：前3条在范围内，第4条恰好在边界(10:30:00)
        assert len(records) == 4

    def test_query_by_dept(self, temp_log_dir):
        """按科室查询"""
        query = AuditLogQuery(log_dir=temp_log_dir)

        records = query.query(dept="放射科")
        assert len(records) == 4

        records = query.query(dept="心内科")
        assert len(records) == 0

    def test_query_by_event_type(self, temp_log_dir):
        """按事件类型查询"""
        query = AuditLogQuery(log_dir=temp_log_dir)

        records = query.query(event_type="EMBED")
        assert len(records) == 2

    def test_query_by_report_id(self, temp_log_dir):
        """按报告ID查询"""
        query = AuditLogQuery(log_dir=temp_log_dir)

        records = query.query(report_id="RPT001")
        assert len(records) == 3

    def test_query_pagination(self, temp_log_dir):
        """分页查询"""
        query = AuditLogQuery(log_dir=temp_log_dir)

        records = query.query(limit=2, offset=0)
        assert len(records) == 2

        records = query.query(limit=2, offset=2)
        assert len(records) == 2

        records = query.query(limit=2, offset=4)
        assert len(records) == 0


# =============================================================================
# EvidencePacker Tests
# =============================================================================

class TestEvidencePacker:
    def test_generate_evidence_pack(self, temp_log_dir):
        """生成举证包"""
        packer = EvidencePacker(log_dir=temp_log_dir, secret_key="test-secret")

        pack = packer.generate_evidence_pack(
            start_time="2026-06-03T00:00:00",
            end_time="2026-06-03T23:59:59",
        )

        assert pack.pack_id.startswith("evp_")
        assert len(pack.chains) == 2  # RPT001 和 RPT002

        # 检查签名
        for chain in pack.chains:
            assert chain.signature is not None

    def test_generate_evidence_pack_by_dept(self, temp_log_dir):
        """按科室生成举证包"""
        packer = EvidencePacker(log_dir=temp_log_dir)

        pack = packer.generate_evidence_pack(
            start_time="2026-06-03T00:00:00",
            end_time="2026-06-03T23:59:59",
            dept="放射科",
        )

        assert pack.dept == "放射科"

    def test_verify_evidence_pack(self, temp_log_dir):
        """验证举证包"""
        packer = EvidencePacker(log_dir=temp_log_dir, secret_key="test-secret")

        pack = packer.generate_evidence_pack(
            start_time="2026-06-03T00:00:00",
            end_time="2026-06-03T23:59:59",
        )

        result = packer.verify_evidence_pack(pack)
        assert result["valid"] is True
        assert result["signature_valid"] is True

    def test_verify_evidence_pack_with_gap(self, temp_log_dir):
        """验证有断链的举证包"""
        packer = EvidencePacker(log_dir=temp_log_dir, secret_key="test-secret")

        # 手动创建一个有断链的举证包
        pack = EvidencePack(
            pack_id="evp_test",
            dept="放射科",
            start_time="2026-06-03T00:00:00",
            end_time="2026-06-03T23:59:59",
        )

        chain = TimestampChain(chain_id="chn_gap", report_id="RPT001")
        chain.add_node(TimestampNode(timestamp="2026-06-03T10:00:00", event_type="EMBED"))
        chain.add_node(TimestampNode(timestamp="2026-06-03T11:00:00", event_type="CONFIRM"))
        chain.sign("test-secret")

        pack.add_chain(chain)

        result = packer.verify_evidence_pack(pack, max_gap_minutes=30)
        assert result["valid"] is False
        assert "chn_gap" in result["gap_report"]


# =============================================================================
# Convenience Function Tests
# =============================================================================

class TestConvenienceFunctions:
    def test_generate_evidence_pack_function(self, temp_log_dir):
        """测试便捷函数"""
        pack = generate_evidence_pack(
            start_time="2026-06-03T00:00:00",
            end_time="2026-06-03T23:59:59",
            log_dir=temp_log_dir,
            secret_key="test-secret",
        )

        assert pack.pack_id.startswith("evp_")
        assert len(pack.chains) == 2

    def test_verify_evidence_pack_function(self, temp_log_dir):
        """测试验证便捷函数"""
        pack = generate_evidence_pack(
            start_time="2026-06-03T00:00:00",
            end_time="2026-06-03T23:59:59",
            log_dir=temp_log_dir,
            secret_key="test-secret",
        )

        result = verify_evidence_pack(
            pack,
            log_dir=temp_log_dir,
            secret_key="test-secret",
        )

        assert result["valid"] is True


# =============================================================================
# Edge Cases
# =============================================================================

class TestEdgeCases:
    def test_empty_logs(self):
        """空日志目录"""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "logs"
            log_dir.mkdir()

            packer = EvidencePacker(log_dir=log_dir)
            pack = packer.generate_evidence_pack(
                start_time="2026-06-03T00:00:00",
                end_time="2026-06-03T23:59:59",
            )

            assert len(pack.chains) == 0
            assert pack.metadata["total_records"] == 0

    def test_chain_with_no_report_id(self, temp_log_dir):
        """无报告ID的记录"""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "logs"
            log_dir.mkdir()

            # 写入无 report_id 的记录
            log_file = log_dir / "audit_20260603.jsonl"
            with open(log_file, 'w', encoding='utf-8') as f:
                record = {
                    "timestamp": "2026-06-03T10:00:00",
                    "event_type": "SYSTEM",
                    "action": "系统启动",
                    "result": "success",
                }
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

            packer = EvidencePacker(log_dir=log_dir)
            pack = packer.generate_evidence_pack(
                start_time="2026-06-03T00:00:00",
                end_time="2026-06-03T23:59:59",
            )

            # 无 report_id 的记录应组成自己的链
            assert len(pack.chains) == 1

    def test_invalid_timestamp_handling(self):
        """无效时间戳处理"""
        chain = TimestampChain(chain_id="chn_001")
        chain.add_node(TimestampNode(timestamp="invalid-time", event_type="EMBED"))
        chain.add_node(TimestampNode(timestamp="2026-06-03T10:00:00", event_type="DETECT"))

        # 不应抛出异常
        gaps = chain.detect_gaps(max_gap_minutes=30)
        assert len(gaps) == 0  # 无效时间戳不参与比较

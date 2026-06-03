"""
M4 举证包核心：时间戳链聚合
聚合指定时间范围内的 AI 参与时间戳链，汇总原始 AI 报告、医生确认记录、时间戳链，
生成结构化举证包。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from reportlab.platypus import SimpleDocTemplate
except ImportError:
    SimpleDocTemplate = None  # type: ignore

logger = logging.getLogger(__name__)


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class TimestampNode:
    """
    时间戳链节点：表示一次 AI 参与事件
    """
    timestamp: str           # ISO 格式时间戳
    event_type: str           # 事件类型：EMBED/DETECT/CONFIRM/EVIDENCE
    report_id: Optional[str] = None
    report_type: Optional[str] = None
    dept: Optional[str] = None
    ai_service_id: Optional[str] = None
    action: str = ""         # 操作描述
    result: str = ""          # 操作结果
    user_id: Optional[str] = None
    rule_id: Optional[str] = None
    watermark_type: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "report_id": self.report_id,
            "report_type": self.report_type,
            "dept": self.dept,
            "ai_service_id": self.ai_service_id,
            "action": self.action,
            "result": self.result,
            "user_id": self.user_id,
            "rule_id": self.rule_id,
            "watermark_type": self.watermark_type,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TimestampNode":
        return cls(
            timestamp=data.get("timestamp", ""),
            event_type=data.get("event_type", ""),
            report_id=data.get("report_id"),
            report_type=data.get("report_type"),
            dept=data.get("dept"),
            ai_service_id=data.get("ai_service_id"),
            action=data.get("action", ""),
            result=data.get("result", ""),
            user_id=data.get("user_id"),
            rule_id=data.get("rule_id"),
            watermark_type=data.get("watermark_type"),
            extra=data.get("extra", {}),
        )


@dataclass
class TimestampChain:
    """
    时间戳链：按时间排序的 AI 参与事件序列
    """
    chain_id: str                          # 链唯一标识
    report_id: Optional[str] = None         # 关联的报告ID
    nodes: List[TimestampNode] = field(default_factory=list)
    start_time: Optional[str] = None       # 链中最早事件时间
    end_time: Optional[str] = None        # 链中最晚事件时间
    signature: Optional[str] = None        # HMAC-SHA256 签名
    signature_time: Optional[str] = None   # 签名时间

    def add_node(self, node: TimestampNode) -> None:
        """添加节点并保持时间顺序"""
        self.nodes.append(node)
        self.nodes.sort(key=lambda n: n.timestamp)
        self._update_time_bounds()

    def _update_time_bounds(self) -> None:
        """更新链的时间边界"""
        if not self.nodes:
            self.start_time = None
            self.end_time = None
            return
        timestamps = [n.timestamp for n in self.nodes if n.timestamp]
        self.start_time = min(timestamps) if timestamps else None
        self.end_time = max(timestamps) if timestamps else None

    def detect_gaps(self, max_gap_minutes: int = 30) -> List[Dict[str, Any]]:
        """
        检测时间戳链中的断链

        Args:
            max_gap_minutes: 允许的最大时间间隔（分钟），超过则视为断链

        Returns:
            断链列表，每项包含 from_node、to_node、gap_minutes
        """
        gaps = []
        for i in range(len(self.nodes) - 1):
            current_node = self.nodes[i]
            next_node = self.nodes[i + 1]

            try:
                current_time = datetime.fromisoformat(current_node.timestamp.replace('Z', '+00:00'))
                next_time = datetime.fromisoformat(next_node.timestamp.replace('Z', '+00:00'))
                gap_minutes = (next_time - current_time).total_seconds() / 60

                if gap_minutes > max_gap_minutes:
                    gaps.append({
                        "from_node": current_node.to_dict(),
                        "to_node": next_node.to_dict(),
                        "gap_minutes": round(gap_minutes, 2),
                    })
            except Exception as e:
                logger.warning(f"时间戳解析失败: {e}")
                continue

        return gaps

    def is_complete(self, max_gap_minutes: int = 30) -> bool:
        """判断时间戳链是否完整（无断链）"""
        return len(self.detect_gaps(max_gap_minutes)) == 0

    def sign(self, secret_key: str) -> None:
        """
        使用 HMAC-SHA256 对时间戳链进行签名

        Args:
            secret_key: 签名密钥
        """
        # 构建签名内容：chain_id + 所有节点时间戳 + 事件类型串联
        sign_data = self.chain_id
        for node in self.nodes:
            sign_data += f"|{node.timestamp}|{node.event_type}|{node.action}"

        signature = hmac.new(
            secret_key.encode('utf-8'),
            sign_data.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()

        self.signature = signature
        self.signature_time = datetime.now().isoformat()

    def verify_signature(self, secret_key: str) -> bool:
        """
        验证时间戳链签名

        Args:
            secret_key: 签名密钥

        Returns:
            签名是否有效
        """
        if not self.signature:
            return False

        # 重新计算签名
        original_signature = self.signature
        self.signature = None  # 清除现有签名以重新计算

        self.sign(secret_key)
        is_valid = self.signature == original_signature

        # 恢复原签名
        self.signature = original_signature

        return is_valid

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "report_id": self.report_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "start_time": self.start_time,
            "end_time": self.end_time,
            "signature": self.signature,
            "signature_time": self.signature_time,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TimestampChain":
        nodes = [TimestampNode.from_dict(n) for n in data.get("nodes", [])]
        chain = cls(
            chain_id=data.get("chain_id", ""),
            report_id=data.get("report_id"),
            nodes=nodes,
            start_time=data.get("start_time"),
            end_time=data.get("end_time"),
            signature=data.get("signature"),
            signature_time=data.get("signature_time"),
        )
        return chain


@dataclass
class EvidencePack:
    """
    举证包：包含多条时间戳链和元数据
    """
    pack_id: str                          # 举证包唯一标识
    dept: str                              # 科室
    start_time: str                        # 查询起始时间
    end_time: str                          # 查询结束时间
    chains: List[TimestampChain] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    generated_by: str = "system"          # 生成操作员

    def add_chain(self, chain: TimestampChain) -> None:
        """添加时间戳链"""
        self.chains.append(chain)

    def get_chain(self, chain_id: str) -> Optional[TimestampChain]:
        """根据 chain_id 获取时间戳链"""
        for chain in self.chains:
            if chain.chain_id == chain_id:
                return chain
        return None

    def detect_all_gaps(self, max_gap_minutes: int = 30) -> Dict[str, List[Dict[str, Any]]]:
        """
        检测所有时间戳链的断链

        Returns:
            dict: chain_id -> 断链列表
        """
        result = {}
        for chain in self.chains:
            gaps = chain.detect_gaps(max_gap_minutes)
            if gaps:
                result[chain.chain_id] = gaps
        return result

    def is_complete(self, max_gap_minutes: int = 30) -> bool:
        """判断所有时间戳链是否完整"""
        return all(chain.is_complete(max_gap_minutes) for chain in self.chains)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "dept": self.dept,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "chains": [c.to_dict() for c in self.chains],
            "metadata": self.metadata,
            "generated_at": self.generated_at,
            "generated_by": self.generated_by,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidencePack":
        chains = [TimestampChain.from_dict(c) for c in data.get("chains", [])]
        return cls(
            pack_id=data.get("pack_id", ""),
            dept=data.get("dept", ""),
            start_time=data.get("start_time", ""),
            end_time=data.get("end_time", ""),
            chains=chains,
            metadata=data.get("metadata", {}),
            generated_at=data.get("generated_at", datetime.now().isoformat()),
            generated_by=data.get("generated_by", "system"),
        )


# =============================================================================
# Audit Log Query
# =============================================================================

class AuditLogQuery:
    """
    审计日志查询器：从 JSONL 文件中高效查询审计记录
    """

    def __init__(self, log_dir: str | Path = "logs"):
        self.log_dir = Path(log_dir)

    def query(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        dept: Optional[str] = None,
        event_type: Optional[str] = None,
        report_id: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        查询审计日志

        Args:
            start_time: 起始时间（ISO 格式）
            end_time: 结束时间（ISO 格式）
            dept: 科室过滤
            event_type: 事件类型过滤
            report_id: 报告ID过滤
            limit: 返回记录数限制
            offset: 偏移量

        Returns:
            匹配的审计记录列表
        """
        records = []
        log_files = self._get_log_files()

        for log_file in log_files:
            try:
                with open(log_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        # 时间过滤
                        if start_time and record.get("timestamp", "") < start_time:
                            continue
                        if end_time and record.get("timestamp", "") > end_time:
                            continue

                        # 科室过滤
                        if dept and record.get("dept") != dept:
                            continue

                        # 事件类型过滤
                        if event_type and record.get("event_type") != event_type:
                            continue

                        # 报告ID过滤
                        if report_id and record.get("report_id") != report_id:
                            continue

                        records.append(record)

            except Exception as e:
                logger.warning(f"读取日志文件失败 {log_file}: {e}")
                continue

        # 按时间排序
        records.sort(key=lambda r: r.get("timestamp", ""))

        # 分页
        return records[offset:offset + limit]

    def _get_log_files(self) -> List[Path]:
        """获取所有日志文件（按日期滚动）"""
        if not self.log_dir.exists():
            return []
        return sorted(self.log_dir.glob("audit_*.jsonl"), reverse=True)


# =============================================================================
# Evidence Packer
# =============================================================================

class EvidencePacker:
    """
    举证包生成器：根据时间范围和科室查询审计日志，聚合时间戳链
    """

    def __init__(
        self,
        log_dir: str | Path = "logs",
        secret_key: Optional[str] = None,
    ):
        self.log_dir = Path(log_dir)
        self.secret_key = secret_key or "default-evidence-secret-key"
        self.audit_query = AuditLogQuery(log_dir)

    def generate_evidence_pack(
        self,
        start_time: str,
        end_time: str,
        dept: Optional[str] = None,
        report_id: Optional[str] = None,
        max_gap_minutes: int = 30,
    ) -> EvidencePack:
        """
        生成举证包

        Args:
            start_time: 查询起始时间（ISO 格式）
            end_time: 查询结束时间（ISO 格式）
            dept: 科室（可选）
            report_id: 报告ID（可选）
            max_gap_minutes: 允许的最大时间间隔（分钟）

        Returns:
            EvidencePack: 包含所有时间戳链的举证包
        """
        from uuid import uuid4

        # 查询审计日志
        records = self.audit_query.query(
            start_time=start_time,
            end_time=end_time,
            dept=dept,
            report_id=report_id,
            limit=10000,
        )

        logger.info(f"查询到 {len(records)} 条审计记录")

        # 构建时间戳链
        chains = self._build_chains(records)

        # 创建举证包
        pack = EvidencePack(
            pack_id=f"evp_{uuid4().hex[:12]}",
            dept=dept or "全部科室",
            start_time=start_time,
            end_time=end_time,
            chains=chains,
            metadata={
                "total_records": len(records),
                "total_chains": len(chains),
                "max_gap_minutes": max_gap_minutes,
            }
        )

        # 对每条链进行签名
        if self.secret_key:
            for chain in pack.chains:
                chain.sign(self.secret_key)

        logger.info(
            f"举证包生成完成: pack_id={pack.pack_id}, "
            f"chains={len(pack.chains)}, records={len(records)}"
        )

        return pack

    def _build_chains(self, records: List[Dict[str, Any]]) -> List[TimestampChain]:
        """
        从审计记录构建时间戳链

        规则：
        1. 同一 report_id 的记录组成一条链
        2. 无 report_id 的记录按时间顺序组成独立节点
        3. 链内节点按时间排序
        """
        from uuid import uuid4

        # 按 report_id 分组
        chains_by_report: Dict[str, List[TimestampNode]] = {}

        for record in records:
            node = TimestampNode(
                timestamp=record.get("timestamp", ""),
                event_type=record.get("event_type", ""),
                report_id=record.get("report_id"),
                report_type=record.get("report_type"),
                dept=record.get("dept"),
                ai_service_id=record.get("ai_service_id"),
                action=record.get("action", ""),
                result=record.get("result", ""),
                user_id=record.get("user_id"),
                rule_id=record.get("rule_id"),
                watermark_type=record.get("watermark_type"),
                extra=record.get("extra", {}),
            )

            report_id = record.get("report_id") or f"no_report_{uuid4().hex[:8]}"

            if report_id not in chains_by_report:
                chains_by_report[report_id] = []
            chains_by_report[report_id].append(node)

        # 构建时间戳链
        result_chains = []
        for report_id, nodes in chains_by_report.items():
            # 按时间排序
            nodes.sort(key=lambda n: n.timestamp)

            chain = TimestampChain(
                chain_id=f"chn_{uuid4().hex[:12]}",
                report_id=report_id if not report_id.startswith("no_report_") else None,
                nodes=nodes,
            )
            chain._update_time_bounds()
            result_chains.append(chain)

        # 按报告数/链ID排序
        result_chains.sort(key=lambda c: (c.report_id or "", c.chain_id))

        return result_chains

    def verify_evidence_pack(
        self,
        pack: EvidencePack,
        max_gap_minutes: int = 30,
    ) -> Dict[str, Any]:
        """
        验证举证包完整性

        Args:
            pack: 举证包
            max_gap_minutes: 允许的最大时间间隔

        Returns:
            验证结果字典
        """
        results = {
            "valid": True,
            "chain_count": len(pack.chains),
            "gap_report": {},
            "signature_valid": True,
            "issues": [],
        }

        # 检查签名
        if self.secret_key:
            for chain in pack.chains:
                if not chain.verify_signature(self.secret_key):
                    results["valid"] = False
                    results["signature_valid"] = False
                    results["issues"].append(f"链 {chain.chain_id} 签名验证失败")

        # 检查断链
        gap_report = pack.detect_all_gaps(max_gap_minutes)
        if gap_report:
            results["valid"] = False
            results["gap_report"] = gap_report
            for chain_id, gaps in gap_report.items():
                results["issues"].append(
                    f"链 {chain_id} 存在 {len(gaps)} 处断链"
                )

        return results


# =============================================================================
# PDF Renderer
# =============================================================================

class PDFRenderer:
    """
    举证包 PDF 渲染器：使用 reportlab 渲染合规 PDF 举证包
    """

    def __init__(self, evidence_pack: EvidencePack, secret_key: Optional[str] = None):
        self.pack = evidence_pack
        self.secret_key = secret_key or "default-evidence-secret-key"

    def render(self, output_path: str | Path) -> Path:
        """
        将举证包渲染为 PDF 文件

        Args:
            output_path: 输出 PDF 路径

        Returns:
            输出文件路径
        """
        if SimpleDocTemplate is None:
            raise ImportError("reportlab is required for PDF rendering: pip install reportlab")

        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Paragraph, Spacer, Table, TableStyle, HRFlowable, PageBreak
        )

        output_path = Path(output_path)
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            leftMargin=20*mm, rightMargin=20*mm,
            topMargin=20*mm, bottomMargin=20*mm,
        )

        styles = getSampleStyleSheet()
        story = []

        # --- Cover Page ---
        story.extend(self._render_cover_page(styles))

        # --- Timestamp Chain Detail ---
        for chain in self.pack.chains:
            story.append(PageBreak())
            story.extend(self._render_chain_page(chain, styles))

        # --- Signature Page ---
        story.append(PageBreak())
        story.extend(self._render_signature_page(styles))

        doc.build(story)
        return output_path

    def _render_cover_page(self, styles) -> list:
        """渲染封面页"""
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.units import mm
        from reportlab.lib.styles import ParagraphStyle

        story = []
        title_style = ParagraphStyle(
            'CoverTitle',
            parent=styles['Title'],
            fontSize=24,
            leading=30,
            alignment=1,  # center
        )
        subtitle_style = ParagraphStyle(
            'CoverSubtitle',
            parent=styles['Normal'],
            fontSize=14,
            leading=20,
            alignment=1,
        )

        story.append(Spacer(1, 30*mm))
        story.append(Paragraph("AI 参与举证包", title_style))
        story.append(Spacer(1, 10*mm))
        story.append(Paragraph("医疗保险飞行检查举证材料", subtitle_style))
        story.append(Spacer(1, 20*mm))

        cover_data = [
            ["生成时间", self.pack.generated_at],
            ["科室", self.pack.dept],
            ["查询起始时间", self.pack.start_time],
            ["查询结束时间", self.pack.end_time],
            ["操作员", self.pack.generated_by],
            ["举证包ID", self.pack.pack_id],
            ["时间戳链数量", str(len(self.pack.chains))],
            ["总记录数", str(self.pack.metadata.get("total_records", 0))],
        ]
        cover_table = Table(cover_data, colWidths=[50*mm, 100*mm])
        cover_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 0), (-1, -1), [colors.white, colors.Color(0.95, 0.95, 0.95)]),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(cover_table)

        warning_style = ParagraphStyle(
            'Warning',
            parent=styles['Normal'],
            fontSize=8,
            textColor=colors.red,
            alignment=1,
        )
        story.append(Spacer(1, 15*mm))
        story.append(Paragraph(
            "本举证包仅供内部审计和医保飞检使用，包含医院内部敏感信息，严禁对外泄露。",
            warning_style
        ))
        return story

    def _render_chain_page(self, chain: TimestampChain, styles) -> list:
        """渲染单条时间戳链详情页"""
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.units import mm
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus.flowables import HRFlowable

        story = []
        header_style = ParagraphStyle(
            'ChainHeader',
            parent=styles['Heading1'],
            fontSize=16,
            leading=20,
        )

        story.append(Paragraph(f"时间戳链详情页", header_style))
        story.append(Spacer(1, 5*mm))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.black))
        story.append(Spacer(1, 3*mm))

        # Chain summary
        chain_info = [
            ["链ID", chain.chain_id],
            ["报告ID", chain.report_id or "（无关联报告）"],
            ["起始时间", chain.start_time or "-"],
            ["结束时间", chain.end_time or "-"],
            ["节点数量", str(len(chain.nodes))],
            ["签名状态", "已签名" if chain.signature else "未签名"],
        ]
        info_table = Table(chain_info, colWidths=[30*mm, 120*mm])
        info_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(info_table)
        story.append(Spacer(1, 5*mm))

        # Node detail table
        if chain.nodes:
            node_header = ["#", "时间戳", "事件类型", "操作描述", "结果"]
            node_rows = [node_header]
            for i, node in enumerate(chain.nodes, 1):
                node_rows.append([
                    str(i),
                    node.timestamp,
                    node.event_type,
                    (node.action[:30] + "..." if len(node.action) > 30 else node.action),
                    (node.result[:30] + "..." if len(node.result) > 30 else node.result),
                ])

            node_table = Table(node_rows, colWidths=[10*mm, 45*mm, 25*mm, 40*mm, 40*mm])
            node_table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('ALIGN', (0, 0), (0, -1), 'CENTER'),
                ('ALIGN', (1, 0), (-1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('ROWBACKGROUNDS', (0, 0), (-1, 0), [colors.Color(0.85, 0.85, 0.85)]),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.Color(0.97, 0.97, 0.97)]),
                ('LEFTPADDING', (0, 0), (-1, -1), 4),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ]))
            story.append(node_table)

        return story

    def _render_signature_page(self, styles) -> list:
        """渲染签名页"""
        from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.units import mm
        from reportlab.lib.styles import ParagraphStyle

        story = []
        title_style = ParagraphStyle(
            'SigTitle',
            parent=styles['Heading1'],
            fontSize=16,
            leading=20,
        )

        story.append(Paragraph("签名验证页", title_style))
        story.append(Spacer(1, 10*mm))

        sig_data = [
            ["签名算法", "HMAC-SHA256"],
            ["生成时间", self.pack.generated_at],
            ["操作员", self.pack.generated_by],
        ]

        for chain in self.pack.chains:
            if chain.signature:
                sig_data.append(["链ID", chain.chain_id])
                sig_data.append(["签名值", chain.signature])
                sig_data.append(["签名时间", chain.signature_time or "-"])

        sig_table = Table(sig_data, colWidths=[35*mm, 120*mm])
        sig_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(sig_table)
        story.append(Spacer(1, 15*mm))

        # Operator signature area
        op_data = [
            ["操作员签字：", ""],
            ["日期：", ""],
        ]
        op_table = Table(op_data, colWidths=[30*mm, 80*mm])
        op_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'BOTTOM'),
            ('LINEBELOW', (1, 0), (1, 1), 0.5, colors.black),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 20),
        ]))
        story.append(op_table)
        return story


# =============================================================================
# Convenience Functions
# =============================================================================

def generate_evidence_pack(
    start_time: str,
    end_time: str,
    dept: Optional[str] = None,
    report_id: Optional[str] = None,
    log_dir: str | Path = "logs",
    secret_key: Optional[str] = None,
) -> EvidencePack:
    """
    一站式生成举证包

    Args:
        start_time: 查询起始时间（ISO 格式）
        end_time: 查询结束时间（ISO 格式）
        dept: 科室（可选）
        report_id: 报告ID（可选）
        log_dir: 审计日志目录
        secret_key: 签名密钥

    Returns:
        EvidencePack
    """
    packer = EvidencePacker(log_dir=log_dir, secret_key=secret_key)
    return packer.generate_evidence_pack(
        start_time=start_time,
        end_time=end_time,
        dept=dept,
        report_id=report_id,
    )


def verify_evidence_pack(
    pack: EvidencePack,
    log_dir: str | Path = "logs",
    secret_key: Optional[str] = None,
    max_gap_minutes: int = 30,
) -> Dict[str, Any]:
    """
    验证举证包完整性

    Args:
        pack: 举证包
        log_dir: 审计日志目录
        secret_key: 签名密钥
        max_gap_minutes: 允许的最大时间间隔

    Returns:
        验证结果字典
    """
    packer = EvidencePacker(log_dir=log_dir, secret_key=secret_key)
    return packer.verify_evidence_pack(pack, max_gap_minutes)
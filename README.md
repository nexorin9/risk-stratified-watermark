# 风险分级水印策略引擎

**Risk-Stratified Watermark Engine**

根据临床场景风险等级动态选择水印强度（危急值报告强水印抗删除、普通报告弱标注低干扰），在合规溯源与医护工作流干扰之间取得平衡。

## 产品定位

目标岗位：信息科工程师（水印配置与日常运维）、医务部（合规制度建设）、医保办（飞检举证）、临床科室（感知水印策略影响）。

触发场景：
- 影像AI报告生成时，自动识别报告类型（危急值 vs 普通），选择对应水印强度并嵌入
- 医保飞检时，运维一键生成「AI参与举证包」，含时间戳链与原始AI报告信息
- 信息科按科室/报告类型配置风险分级规则，规则变更自动生效无需重启

## 核心模块

| 模块 | 职责 |
|------|------|
| M1. 规则配置层 | 风险分级规则库（JSON Schema）+ 冲突检测+版本管理 |
| M2. 水印嵌入引擎 | 双模水印（强水印频域/弱水印空间域）+ 元数据注入 |
| M3. 水印检测API | 接收截图/PDF，检测水印强度并还原AI报告基本信息 |
| M4. 举证包生成器 | 汇总时间戳链+原始AI报告+医生确认记录，生成PDF/JSON举证包 |
| M5. 审计日志层 | 全链路 JSONL 日志，支持历史查询与飞检举证 |
| M6. HIS适配层 | REST API + CLI 双入口，支持文件级与API级两种集成模式 |

## 技术栈

- Python 3.11+
- FastAPI（API服务）
- Typer（CLI命令行）
- SQLite（本地存储）
- Pillow/OpenCV（图像处理）
- ReportLab（PDF生成）

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置

复制 `.env.example` 为 `.env`，根据需要修改配置：

```bash
cp .env.example .env
```

### 启动API服务

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### 使用CLI

```bash
# 查看帮助
python -m src.cli --help

# 添加规则
python -m src.cli rules add --report-type CT --dept radiology --strength strong

# 嵌入水印
python -m src.cli embed single --input report.png --output watermarked.png --report-metadata metadata.json

# 生成举证包
python -m src.cli evidence generate --start-time "2024-01-01" --end-time "2024-01-31" --dept radiology --output evidence.pdf
```

## API端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/ready` | GET | 服务就绪检查 |
| `/rules` | GET | 查询所有规则 |
| `/rules/{report_type}` | GET | 按报告类型查询规则 |
| `/rules/strategy` | GET | 查询水印策略 |
| `/embed` | POST | 嵌入水印 |
| `/detect` | POST | 检测水印 |
| `/evidence` | POST | 生成举证包 |
| `/audit/logs` | GET | 查询审计日志 |

## 目录结构

```
risk-stratified-watermark/
├── src/
│   ├── main.py          # FastAPI主入口
│   ├── cli.py           # Typer CLI入口
│   ├── rule_engine.py   # 规则配置层
│   ├── watermark_core.py # 水印嵌入引擎
│   ├── detector.py      # 水印检测
│   ├── evidence.py      # 举证包生成
│   ├── audit.py         # 审计日志
│   └── his_adapter.py   # HIS适配层
├── tests/
├── docs/
├── requirements.txt
├── config.yaml
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 部署

### Docker部署

```bash
docker-compose up -d
```

### 本地部署

```bash
pip install -r requirements.txt
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

## 验收测试

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 嵌入检测流程
curl -X POST http://127.0.0.1:8000/embed -F "file=@report.png" -F "metadata=@metadata.json"

# 举证包生成
curl -X POST http://127.0.0.1:8000/evidence -H "Content-Type: application/json" -d '{"start_time":"2024-01-01","end_time":"2024-01-31","dept":"radiology"}'
```

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
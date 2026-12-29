# Minho AI Daily

聚焦 **Agent & Harness · Agent Eval · RSI · Training & Post-Training · AI Infra · Diffusion & Multimodal · Frontier · 人文思考** 的自动化多源 AI 工程日报系统。全链路基于纯 Python 3.9+ 标准库构建（零第三方运行时依赖），产出结构化归档账本、零构建静态站点、按月分片检索索引与 Atom 1.0 订阅源。

- 线上站点：https://minho1060.github.io/minho-ai-daily/
- Atom RSS：https://minho1060.github.io/minho-ai-daily/feed/atom.xml

---

## 系统拓扑与运行时序

系统采用**常驻公众号网关与无状态构建容器解耦**的运行形态，可在 GitHub Actions 定时任务或本地 CLI 直接执行：

- **外部信源**：微信公众号经自建常驻 `we-mp-rss` 服务提供鉴权 Atom 流，并配公共 `wechat2rss` 节点主备回退；其余信源直连论文与社区公开 API 及标准 RSS/Atom 流，由 [site.config.json](site.config.json) 声明式管理。
- **模型服务**：默认经 OpenAI 兼容协议对接 **Google Gemini API**，采用混合双模型分工（Stage 1 `gemini-3.5-flash-lite` 全量快筛 + Stage 2 `gemini-3.8-flash` 深读精编），支持切换任意兼容端点或使用本地 Agent 交互策展。
- **归档与发布**：`data/daily/YYYY-MM-DD.json` 作为唯一真相源提交至 GitHub 仓库（次日回流用于跨 30 日历史去重），同时编译静态站点与 Atom 订阅源部署至 GitHub Pages。

![系统拓扑与外部依赖](docs/topology.svg)

每日北京时间 `08:30` 由常驻 `we-mp-rss` 预同步订阅公众号；`09:00` GitHub Actions 拉起构建流水线完成拉取、双阶段策展、短 ID 回填与发布：

![每日构建与外部交互时序](docs/sequence.svg)

---

## 处理链路与核心机制

![端到端处理链路](docs/pipeline.svg)

### 默认信源矩阵（7 档位 · 17 信源）

| 档位 (`tier`) | 默认启用信源 | 接入方式 |
| :--- | :--- | :--- |
| `papers` | HF Daily Papers、arXiv (`cs.AI` / `CL` / `LG` / `CV`) | 官方 API，保留完整摘要并提取 `arxiv:<id>` 与仓库实体键 |
| `official` | OpenAI News、Hugging Face Blog、Google DeepMind、Google Research、GitHub Blog | 标准 RSS/Atom，提取最长去标签正文（≤1800 字） |
| `engineering` | Simon Willison、Lil'Log、Latent Space、Ahead of AI | 标准 RSS/Atom，保留长文摘要与正文（≤1800 字） |
| `opensource` | GitHub Hot AI | 双路组合：GitHub Trending（中性新鲜度）+ 近 30 天新建高星 API |
| `community` | Hacker News | Algolia 首页高分讨论（AI 过滤），记录 `hn_id` 供按需补拉热评 |
| `builders` | X Builders、AI Podcasts | 对接 `follow-builders` 公开源，播客跳过片头保留核心讨论 |
| `media` | 量子位、微信公众号（腾讯技术工程、阿里技术、海外独角兽、Z Finance） | 标准 RSS + 自建 `we-mp-rss` / 公共 `wechat2rss` 桥接拉取 |

### 核心工程设计

- **跨语言去重与公平预排**：源内热度经 `ln(1 + heat)` 压缩与区间归一化（无热度源取中性基线 `0.45`）；基于规范化 URL、`arxiv:` / `github:` 实体键与标题 Jaccard（`≥ 0.45`）执行并查集聚类；对近 30 日已发布相同 URL 直接硬过滤剔除，同论文/仓库实体出现全新外链报道时保留并软降权（`-0.35` 且禁入头版），输出无 URL 候选池 `E001..E2xx`（上限 250）。
- **双模型去锚定策展**：Stage 1 单次通览全池紧凑标题，输出 `35–45` 条入围短 ID 与 `3–5` 条纯文本全盘宏观观察（自动剥离短 ID 防跨池误引）；Stage 2 不输入原始 URL 与规则猜测分类，仅依据宏观观察、8 条主线互斥边界、编辑品位与补全后的深文本生成日报 JSON。
- **按需深文本补全与安全边界**：仅对入围且正文 `< 400` 字的条目 8 线程并发补抓 GitHub `README.md`、公开网页 `<article>/<main>` 正文或 HN 原帖与热评（≤1600 字）；全链路执行公网 SSRF 防护、四态健康监控（`live` / `degraded` / `cached` / `failed`）与子源级磁盘缓存降级，反爬或异常链接静默降级。
- **确定性门禁与短 ID 回填**：前置轻量机械规范化修正无害格式瑕疵，再强校验短 ID 闭环、头版新鲜度与主线覆盖、趋势双证据及零禁用套话（未过时仅携最新一轮错误定长修复 `≤ 2` 轮）；最终由构建器按短 ID 确定性回填真实 URL、多源共振链接与热度，从根源消除外链幻觉。

---

## 目录结构

```text
minho-ai-daily/
  site.config.json        # 声明式总配置（信源、8 条主线边界、排序权重、品位与词表、模型端点）
  scripts/daily.py        # CLI 入口（sources / collect / curate / build / validate / eval / run）
  src/daily/
    sources/              # 8 类信源适配器与 8 线程并发调度器
    net.py                # 公网 SSRF 防护、URL 规范化、实体键提取、HTML 清洗与磁盘缓存
    dedup.py / rank.py    # 热度归一化、跨语言并查集聚类、30 日分级历史去重与五因子预排序
    enrich.py             # 入围短摘要候选的按需并发正文补抓
    curate.py             # OpenAI 兼容客户端、双阶段策展、机械规范化与定长修复环
    validate.py           # 策展反幻觉门禁与发布前静态产物/RSS 完整性校验
    build.py / eval.py    # 短 ID 确定性回填、静态站/月分片/Atom 编译与黄金样本评测引擎
  data/daily/             # 每日归档唯一真相源（YYYY-MM-DD.json）
  site/                   # 零构建静态前端（明暗双主题、信源筛选、趋势证据跳转、Track 时间线）
  docs/                   # 系统拓扑图、运行时序图与处理链路图（SVG）
  tests/                  # 全链路单元测试
```

---

## 本地运行与评测

环境仅需 Python 3.9+：

```bash
# 查看信源状态、运行单元测试、离线评测与产物完整性校验
python3 scripts/daily.py sources
python3 -m unittest discover -s tests -v
python3 scripts/daily.py eval --mock
python3 scripts/daily.py validate
```

**模式 A：API 全自动运行（兼容 Gemini / DeepSeek / OpenAI）**

```bash
export LLM_API_KEY="your-api-key"
# 默认对接 Google Gemini OpenAI 兼容端点，可按需覆盖：
export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
export LLM_STAGE1_MODEL="gemini-3.5-flash-lite"
export LLM_MODEL="gemini-3.8-flash"

python3 scripts/daily.py run --force
# 基于 evals/golden/ 样本做多模型横评：
python3 scripts/daily.py eval --models gemini-3.8-flash,gemini-3.5-flash-lite
```

**模式 B：本地 Agent 交互策展（零 API 费用）**

```bash
python3 scripts/daily.py collect --out out/candidates.json --dump-for-agent
# 由本地 Agent 按契约写出 out/curated.json 后回填编译：
python3 scripts/daily.py build --candidates out/candidates.json --curated out/curated.json --curation-mode agent
python3 scripts/daily.py validate
python3 -m http.server 8080 --directory site
```

---

## 自动日更与自定义配置

1. **GitHub Actions 部署**：在仓库 **Settings → Pages** 将 Source 设为 **GitHub Actions**；在 **Actions Secrets** 中配置 `LLM_API_KEY`（或 `GEMINI_API_KEY`），按需配置自建公众号网关 `WECHAT_RSS_BASE_URL`、`WECHAT_RSS_AUTH_TOKEN` 及异常告警 `ALERT_WEBHOOK_URL`（支持飞书 / Slack / Discord 等 JSON Webhook），可选通过 **Variables** 覆盖 `LLM_BASE_URL`、`LLM_MODEL`、`LLM_STAGE1_MODEL`。[.github/workflows/daily.yml](.github/workflows/daily.yml) 每日北京时间 `09:00` 自动运行并通过 `actions/cache` 滚动持久化信源缓存，也支持手动 `workflow_dispatch`（含 `dry_run` 试跑）。
2. **自定义扩展**：直接编辑 [site.config.json](site.config.json)（或用不入库的 `site.config.local.json` 本地覆写）即可开关信源、追加标准 RSS 节点、接入 `we-mp-rss` `feed_id` 公众号，或调整技术主线边界与编辑偏好。

## License

[MIT](./LICENSE)

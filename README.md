# Minho AI Daily

聚焦 **Agent & Harness · RSI · Training & Post-Training · AI Infra · Diffusion & Multimodal** 的自动化多源 AI 工程日报系统，编译为零构建静态网页与 Atom 1.0 RSS 订阅源。

- 线上站点：https://minho1060.github.io/minho-ai-daily/
- Atom RSS：https://minho1060.github.io/minho-ai-daily/feed/atom.xml

## 架构与数据流

整条流水线由纯 Python 3.9+ 标准库实现（零第三方依赖），静态前端使用原生 HTML / CSS / JS，历史账本以 `data/daily/YYYY-MM-DD.json` 为唯一真相源。

```mermaid
flowchart LR
    S["Declarative Sources (site.config.json)"] --> N["Safe Fetch & 3-State Health (live / cached / failed)"]
    N --> D["Entity & Cross-Day Union-Find Dedup"]
    D --> R["Track Match & Half-Life Ranking (E001..E080)"]
    R --> C["Dual-Mode Curator (OpenAI-Compat API / Local Agent)"]
    C --> V{"Pre-Ingest Validator (Schema / IDs / Clichés)"}
    V -->|"Repair Loop (<= 2 rounds)"| C
    V -->|"Pass"| B["Short-ID Hydration & Static Compiler"]
    B --> O["data/daily/*.json + site/ (Sharded Search + Atom RSS)"]
```

### 核心工程特性

1. **声明式自选信源与三态健康监控**：在 `site.config.json` 中按 `enabled` 开关与参数配置 HF Daily Papers、arXiv 多学科、Hacker News、GitHub Hot AI、官方 Lab / 工程博客 RSS、Builder 动态与中文 RSS；新增标准 RSS/Atom 源无需改代码。网络层内置 SSRF 内网拦截、gzip 自动解压、响应大小上限与单源持久化缓存，并严格区分 `live` / `cached` / `failed` 三态健康度。
2. **实体级跨语言去重与跨日降权**：从链接与文本中规范化提取 `arxiv:<id>` 和 `github:<owner>/<repo>` 实体键，结合并查集实现中英文跨源共振合并；同时比对近 4 天历史归档并对已报道条目降权，配合 36 小时半衰期指数衰减突出当日一手进展。
3. **双模策展与前置校验自修复闭环**：支持 GitHub Actions 定时调用 OpenAI 兼容 API（默认对接 Google AI Studio Gemini OpenAI 兼容端点）全自动日更，也支持本地导出无 URL 候选摘要由任意 Agent 接管策展。构建前通过确定性门禁校验字段契约、短 ID 存在性、证据锚点覆盖与禁用套话词表，API 模式下自动将结构化错误回传给模型做最多 2 轮定向修复，最终按短 ID 确定性回填真实 URL 与热度指标。
4. **内置策展评测引擎（`eval`）**：基于 `evals/golden/` 固定样本提供 `--mock` 离线回归评测与 `--models` 多模型实跑评测，输出合法 JSON 率、首轮通过率、修复恢复率、幻觉 ID 数、套话违规数、延迟与 Token 消耗报告。
5. **极简静态前端与按月分片 Track 时间线**：支持浅色 / 深色双主题切换、悬浮信源状态与视图过滤窗、趋势判断 `[E001]` 证据锚点跳转高亮，以及按 `Track` 纵向浏览并支持按天折叠的按月分片懒加载时间线。

## 本地快速上手

无需安装第三方包，Python 3.9+ 直接运行：

```bash
# 查看已配置信源与开关状态
python3 scripts/daily.py sources

# 运行单元测试与离线评测套件
python3 -m unittest discover -s tests -v
python3 scripts/daily.py eval --mock
```

### 模式 A：API 全自动运行（兼容 Gemini / DeepSeek / OpenAI）

```bash
export LLM_API_KEY="your-api-key"
# 默认即指向 Gemini OpenAI 兼容端点与 gemini-3.8-flash，可按需覆盖：
export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
export LLM_MODEL="gemini-3.8-flash"

python3 scripts/daily.py run --force
```

多模型横评（基于 `evals/golden/` 样本）：

```bash
python3 scripts/daily.py eval --models gemini-3.8-flash,gemini-3.5-flash-lite
```

### 模式 B：本地 Agent 交互策展（零额外 API 费用）

```bash
# 1. 采集去重并打印无 URL 候选摘要
python3 scripts/daily.py collect --out out/candidates.json --dump-for-agent

# 2. 由当前 Agent 按契约写出 out/curated.json 后回填编译并校验
python3 scripts/daily.py build --candidates out/candidates.json --curated out/curated.json --curation-mode agent
python3 scripts/daily.py validate

# 3. 本地静态预览
python3 -m http.server 8080 --directory site
```

## GitHub Actions 自动日更与 Pages 部署

1. 在仓库 **Settings → Pages → Build and deployment** 中将 Source 设为 **GitHub Actions**。
2. 在 **Settings → Secrets and variables → Actions** 中配置：
   - Secret：`LLM_API_KEY`（或 `GEMINI_API_KEY`）。未配置时 `daily.yml` 会安全跳过，不会影响现有归档。
   - Optional Variables：`LLM_BASE_URL`（默认 `https://generativelanguage.googleapis.com/v1beta/openai/`）、`LLM_MODEL`（默认 `gemini-3.8-flash`）。
3. `.github/workflows/daily.yml` 默认每天北京时间 `09:00` 触发采集、策展、构建、校验并提交部署，也支持在 Actions 页面通过 `workflow_dispatch` 手动指定日期、模型、信源或 `dry_run` 模式。

## 自定义信源与微信公众号接入

编辑 `site.config.json`（或创建不入库的 `site.config.local.json` 做本地覆写）：
- 在 `sources` 中修改 `enabled` 开关，或直接追加新的 `"type": "rss"` 节点即可接入新博客/媒体；
- 在 `tracks` 中增删关键词调整主线（当前覆盖 `Agent & Harness`、`Agent Eval`、`RSI`、`Training & Post-Training`、`AI Infra`、`Diffusion & Multimodal`、`人文思考`、`Frontier`）；
- 在 `curation.banned_cliches` 中维护需要确定性拦截的套话词表。

### 指定微信公众号每日拉取（`wechat_mp`）

由于微信公众平台没有公开免登录 RSS/API，本项目通过专用的 `wechat_mp` 适配器对接标准微信公众号 RSS 桥（如自建开源 [WeWe-RSS](https://github.com/cooderl/wewe-rss) 或 [Wechat2RSS](https://github.com/ttttmr/Wechat2RSS)），支持两种零改动配置方式：

1. **单号直填 `feed_url`**：在 `site.config.json`（或本地不入库的 `site.config.local.json`）的 `wechat-mp.accounts` 中添加目标公众号并填好对应的 Atom / RSS / JSON 订阅链接，设 `"enabled": true`，可顺手配置 `"default_tracks": ["人文思考"]` 自动归类。
2. **统一自建网关（适合 GitHub Actions 自动拉取）**：将自建 WeWe-RSS 的基础地址（如 `https://your-wewe-rss.example.com/feeds/`）存入 GitHub Secret `WECHAT_RSS_BASE_URL`（可选 `WECHAT_RSS_AUTH_TOKEN`），之后每加一个公众号只需在 `accounts` 里填 `name` 与 `feed_id`，无需把私有服务地址写进公开仓库。

## License

[MIT](./LICENSE)

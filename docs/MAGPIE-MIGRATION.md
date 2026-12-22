# Magpie 运行时迁移说明

## 当前结论

AetherForge 的运行时配额、模型目录和 M1 价格同步已经由本机 Magpie 网关提供。

旧的 ccSwitch 和 CodexBar 名称只保留为兼容接口与历史 M1 标识。它们不再作为运行时数据源。

## 运行边界

- Magpie 地址默认是 `http://127.0.0.1:3425`
- 适配器只访问 loopback HTTP 端点
- 不读取 ccSwitch 数据库
- 不执行 CodexBar 命令
- 不把密钥或原始敏感响应返回给调用方
- 配额不可用时只回退到 AetherForge 自己的本地预算记录
- 通用 `aetherforge` 路由模型不会被当作具体 Provider 的模型

## 数据路径

凭据配额通过 `llm_gateway.magpie_client.fetch_magpie_quota` 读取。

模型目录通过 `gateway_models` 读取。M1 同步也只使用 Magpie 模型目录，并按明确的 `owned_by` 映射排除通用路由模型。历史 `fetch_brew_models()` 函数名仍保留，但不再启动外部 `models` CLI。

价格从 Magpie 的 `pricing.prompt` 和 `pricing.completion` 读取，并换算为 M1 每千 Token 价格。

## 兼容范围

- `codexbar_available()` 保留为兼容查询，固定返回不可用
- `fetch_codexbar_quota()` 保留为兼容入口，实际转发到 Magpie
- `import_from_cc_switch()` 保留为无副作用空操作
- `ENG-CC-SWITCH` 保留在旧 M1 YAML 中，用于兼容历史模型定义
- 新生成的同步元数据使用 `magpie`

## 运行验证

最近一次核验结果如下。模型数量是核验时的动态读数。

- AetherForge 全量测试通过 675 项
- Magpie 定向回归通过 31 项
- Ruff 检查通过
- Python 编译检查通过
- `git diff --check` 通过
- MkDocs 严格模式构建通过
- 主包和 Gateway 包均构建成功
- Gateway wheel 在独立解包目录中导入成功
- Cockpit 受管入口显示 `cc-switch → magpie`
- Cockpit 受管入口显示 `codexbar → magpie`
- Magpie 运行态返回 380 个模型和 27 条配额记录
- AetherForge 代理的 `http://127.0.0.1:9290/health` 返回 `status=ok`
- Magpie `3425` 没有根路径 `/health`，适配器以 `/v1/models` 的成功响应作为 Magpie 可读性检查

## 维护者核验命令

确认本机 Magpie 网关可读：

```bash
curl -fsS http://127.0.0.1:3425/v1/models
curl -fsS http://127.0.0.1:3425/v1/magpie/quotas?kept=1
```

确认 AetherForge 代理健康：

```bash
curl -fsS http://127.0.0.1:9290/health
```

执行不写入 M1 的受控预览：

```bash
uv run python scripts/m1-sync.py --dry-run
```

严格文档构建：

```bash
uv run --extra docs mkdocs build --strict
```

## 验收边界

- 运行时来源已经切换到 Magpie，但本次没有执行真实 M1 写入
- 旧兼容函数的存在不代表旧数据库或旧 CLI 会被访问
- 本次验证证明当前候选工作树和构建产物可用，不代表已经提交、推送或部署到其他环境
- 模型和配额数量属于运行时读数，不能作为固定版本承诺

## 尚未执行的动作

当前改动仍在工作树中，尚未提交、推送或部署。M1 尚未执行真实写入同步，只有受控 dry-run 和回退验证。

# AetherForge 引导与使用手册

> LLM 推理网关：本地 / 边缘模型统一接入与路由。

## 这是什么

AetherForge 把本地与边缘的模型推理统一成网关：模型目录、路由、配额与降级，
向上层（编排器、Agent）提供一致的调用面。

## 安装

```bash
uv sync
```

## 快速开始

```bash
uv run aetherforge --help
uv run aetherforge-mcp --help
```

## 命令参考

| 入口 | 用途 |
|---|---|
| `aetherforge` | 推理网关 CLI |
| `aetherforge-mcp` | MCP 服务 |

## 示例

- [examples/aetherforge_demo.sh](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/examples/aetherforge_demo.sh)

## 延伸阅读

- [README.md](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/README.md) · [docs/DEVELOPMENT.md](DEVELOPMENT.md)

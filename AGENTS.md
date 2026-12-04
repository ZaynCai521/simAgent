## Git 提交

- 仅在用户明确要求时创建本地提交；用户允许本地提交不代表允许推送到远程。
- 提交前检查 `git status` 和暂存区 diff。
- 只暂存本次任务相关的文件；不要把已有的无关修改或未跟踪文件带入提交。
- 未经明确要求，不改写、撤销或覆盖已有提交和用户修改。
- 不提交 API key、凭据、`.env` 文件或其他敏感信息。
- 如果本地提交遇到沙箱权限限制，按需申请沙箱外权限，仅用于已获授权的本地提交。

## 提交信息格式

- 标题使用英文和 Conventional Commits 格式，例如 `feat: ...`、`fix: ...`、`refactor: ...`、`docs: ...`、`chore: ...`。
- 可以添加 scope，例如 `fix(agent): handle invalid tool arguments`。
- 正文使用中文；每段一句，最多四段，说明改动目的和结果。

## Python 环境与 API Key

- 本项目使用 `rward` 虚拟环境；Python 解释器路径为 `/home/user1/miniconda3/envs/rward/bin/python`。
- 运行项目时使用上述解释器，避免误用系统 Python。
- DeepSeek API Key 从项目根目录的 `.env` 文件读取，配置项为 `DEEPSEEK_API_KEY`。
- `.env` 已加入 Git 忽略规则；不要输出、提交或写入代码中的 API Key。

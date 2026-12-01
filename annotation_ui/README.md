# 标注界面

本目录包含三个独立标注入口，均读取 `uies_eval/datasets` 下的原图和增强结果，标注结果及匿名映射随独立 ZIP 恢复，GitHub 不存放这些数据。

| 入口 | 任务 | 端口 |
|---|---|---:|
| `start_app.sh` | 单人：场景内最佳增强结果与五组成对比较 | 7861 |
| `multi_user/start_app.sh` | 同类任务，增加个人账号和登录绑定 | 7863 |
| `multi_user_largescale/start_app.sh` | 两阶段：场景内 best、跨场景 A/B1/B2 | 7864 |

模型/数据恢复、环境和账号初始化参见仓库根 README。三个入口互不复制账号与标注文件；不要将不同流程的 JSON 相互混用。

单人标注使用 `annotators.json` 中的人员名单；另外两套界面分别通过自己的 `start_app.sh --init-admin`、`--add-user USERNAME` 初始化登录。恢复旧标注时使用原用户名，但可设置新的密码。

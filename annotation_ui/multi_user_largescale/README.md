# 两阶段多人标注

入口：`bash annotation_ui/multi_user_largescale/start_app.sh`，默认端口 7864。发布版使用共享 `bench_ui` 环境、不限制操作系统账户；可用 `--exact-port 7879` 固定端口。账号与模型/数据恢复见根 README。

Task1 为每个场景选择一个最佳增强方法。Task2 根据完整合法 Task1 投票冻结每场景 best，每组抽取十个不同场景的原图—增强图对。

新 schema 4 的同一批 A/B1/B2 共用锚点与十个场景：

- A：十个场景均取自身 best；
- B1：锚点取 best，其余九个场景各自随机取 nonbest；
- B2：十个场景各自随机取 nonbest，与 B1 独立抽取，允许相同。

每轮每个有效场景作为锚点一次，M 个场景、n 轮共 `3*M*n` 组。`task2_config.json` 控制循环数，`task_1_complete.json` 的数据集值 0/1 控制阶段锁。两份配置、正式标注、Task1 映射以及已有 Task2 冻结映射全部属于数据，只在独立 ZIP 中恢复。

已有 schema 3 快照按历史规则继续使用，不能在迁移时自动升级或重抽；恢复文件必须原样配套。若开展新一轮实验，应另建备份并明确重置该轮映射与标注，而不是手改已有快照。UIEB 当前没有冻结 Task2 快照，部署恢复不会为其自动生成。

保留管理与缓存入口：

```bash
bash annotation_ui/multi_user_largescale/start_app.sh --init-admin
bash annotation_ui/multi_user_largescale/start_app.sh --add-user USERNAME
bash annotation_ui/multi_user_largescale/start_app.sh --prepare-cache UIEB
```

展示缓存可重新生成，不随 ZIP 迁移。没有包含旧的 hhc 专用后台服务脚本、统计输出、历史导入工具或其他未使用界面。

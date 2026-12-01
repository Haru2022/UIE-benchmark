# 原流程多人标注

`bash annotation_ui/multi_user/start_app.sh`，默认端口 7863，共用 `bench_ui` 环境。账号初始化见根 README。

每个原图场景选择一个最佳增强方法，并完成五组方法对的相对比较。匿名方法编号映射由 `method_mappings` 固定，所有用户共用；结果保存在独立的 `annotation_results/<dataset>/<username>_eval.json`。图片、映射和标注全部随独立 ZIP 恢复，不进入 Git。

账号库与 `multi_user_largescale` 独立。恢复数据后，以原用户名重新创建账号即可续标；不要把旧密码哈希上传或手工把另一套 UI 的结果复制到本目录。

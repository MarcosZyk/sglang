# Head 内临时缓冲复用修正

cooperative_head_reuse.inc 是已落地候选；cooperative_head_before.inc 保存修正前源码。原 cooperative_head.inc 已更新，旧 diagnostic builder 也已适配。

所有项目代码执行、构建、测试和统计使用 Docker amx-a3b-bench。host 的 run_campaign_host.sh 只负责 flock、暂停/恢复其他实验容器和 docker exec。

入口：
1. patch_and_build.py：从 legacy_core 的冻结输入生成复用诊断 core。
2. build_serving.py：构建普通/observer graph，生成 serving runner。
3. validate.py：跨几何、连续 state 续接、缓存扩容和完整 graph 验证。
4. run_campaign_host.sh：三次独立模型加载的请求级配对，以及三种固定实现 observer。
5. analyze.py：按七指标汇总；保留 A/A、进程范围、逐请求输出与时钟。

实际测量 runtime 版本见 runtime_study_prep_measured.py；当前 runtime 优先加载 legacy_core 中同 SHA 的旧二进制。重建旧 diagnostic builder 会改变旧缓存目录中的实现，因此旧→新对照应使用不可变 legacy 副本。apply_delivery.py 是本次一次性落地脚本，要求原始源码 SHA 尚未变化；不应反复运行。

结果同步到本目录 evidence；远端结果位于 /workspace/reports/kda_system/intra_head_allocation_fix_20261202。

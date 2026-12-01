# MA-RSI

Train 使用 BBO、Inventory、Graph 和 DCF。Test 使用 Device I–V 和 TDD。公开任务快照由 repro/check_setup.py 校验。

当前已接通 BBO、Inventory 的独立搜索入口。run.sh --probe-bbo SEED 运行三版探针，--search-bbo SEED 默认五版，--train-bbo SEED 从双父配置起跑，按任务官方时限搜索至八个通过公开 selfcheck 且源码哈希不同的版本。两份父配置和新增节点均使用 s2 及八项基础工具，已有节点可在指定模型池内换模。

Inventory 普通搜索使用 --search-inventory SEED 3 开展三版验收，--train-inventory SEED 使用八版正式预算。终选使用官方 mapped reward，距最高分 0.01 内的多名候选各复测一次，回执一致后按分数及较早尝试排序。冻结后 training_evidence.json 关联实际父子改动、哈希及分差。

每次尝试的源码、配置、公开回执及节点交付留在独立 run。events.jsonl 记录本轮观察和候选决策，public_selection.json 指向冻结版本。Inventory 的共享前缀与配对实验使用 inventory_prefix.py 和 inventory_pair.py。训练证据和待验证的规则保存在来源 run 中，跨题使用需要独立验证。

正式批量运行前仍需验收其余任务入口、冻结策略的 Test 读取和最终提交。OpenRouter 的独立凭据仅供两个指定模型使用，当前 BBO 入口使用内网四模型。

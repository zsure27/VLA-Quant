# 061 · 低秩补偿与升位独立复核

本轮 20261231-061-bit-rank-v3。只用 061，主机 autodl-container-b9be4c9ca8-1852b227，端口40154，经 .local/061_remote.py 固定主机密钥，GPU-e82e143d-7938-5a2f-aea4-56c7f962e5e3，RTX 4090。旧轮训练不重跑。Windows 保持开启。Codex 心跳 ccfcc269-f6e7-4daf-8b23-96babbf5ca22，15 分钟。额度只读 scripts/read_primary_usage_app_server_v1.py 新鲜 primary 300 分钟，失败可重试，15/10/3。guard_v3.py PID1400 仅连续空闲保护。私有增量预算 2 GiB，原始资料不进公开 Git。最终一次同步，关 061 后停止心跳。

上轮开发初态5、15全成功。新增同10任务初态6、16各一次及精确重建，未查成败选择，历史可能重叠，不作未见泛化。不使用25、35或旧分支。全部重建通过后做六路径同观测与单块替代。无论方向均不训练选择器。若重建失败先审查，不冒充干预。

C=/root/autodl-tmp/trajectory-drift-20261107/control/20261231-061-bit-rank-v3，O=/root/autodl-tmp/trajectory-drift-20261107/control/20261230-061-bit-rank-v2，R=/root/autodl-tmp/trajectory-drift-20261107，PY=$R/envs/oft/bin/python。运行时 export R，cd "$C"，export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$O/payload/source-v2:$R/sources/openvla-oft:$R/sources/LIBERO。functions.exec 若有持久绑定 await eval(load('run'))(load('env')+命令)；勿打印连接助手。上轮有效父文件73项、实际底座和训练数据已核对。parent.json SHA 2656f0bea0d291b924a7340db5bc0badba350e38e1e97be698e73dbbb0bf782e。

14:20:06 通过 qvla.infra 独立启动 repL20，plan 文件SHA394f241083ebf48a2c8765e71464cd418135c48f12c0eb6158a3740454417d56。14:21:11 python1358 CPU110% 显存16845MiB。注册 primary used13% reset1798715814 仅历史。
每次只查当前 *.exit、终态 gate.json 摘要、GPU/进程/盘和新鲜额度。repL20 exit0 PASS_L_RECONSTRUCT_20 且20对唯一精确后执行 $PY dispatch.py replay01 '新鲜额度JSON'，字段 usedPercent,windowDurationMins,resetsAt,time(秒)。replay01 exit0 PASS_MATCHED_NATIVE_REPLAY_80 后核对输入与动作 SHA，再 $PY dispatch.py branch60 '新鲜额度JSON'。dispatch.py 每次只发一项，已准备语法检查通过未执行。失败保留并按完整病例去重。branch60 exit0 PASS_PAIRED_SINGLE_CHUNK_60 后参考 scripts/bit_rank_pilot_v1/archive_pilot.py 逐SHA审计并归档，注意本轮 dev 目录 repL20，排除链接 spatial/payload 和父轮原始，不把旧脚本的路径白名单直接套用。统计 R/H 与实际 L 配对，注意本轮 L 不保证成功。合并任务卡、按约定同步与关闭本轮061。
14:33 首次心跳实触发。repL20 exit0 PASS_L_RECONSTRUCT_20，10任务初态6、16共20唯一轨迹，成功20/20且重建20/20精确，264查询。14:34:20 启动 replay01，14:34:36 PID2137 初始化。后续先核验 replay01.exit 和 gate.json 及各侧输入动作 SHA 后 dispatch.py branch60。初态6、16同样存在成功率天花板，不从中推断救回能力。
14:48 心跳 replay01 exit0 PASS_MATCHED_NATIVE_REPLAY_80。六路径同输入与各动作 SHA 均核验通过，126 唯一状态，80 中点640步。L/R/H 平移指令差 0.15295/0.15566/0.10460，旋转 0.03367/0.03405/0.02372，夹爪分歧均6。14:48:58 已派发 branch60，14:49:14 进程4365 CPU103% 初始化。终态后核对120条 SHA 与配对、剩余查询、成败，按约定收尾。
15:03 心跳 branch60 exit0，120/120 SHA 和配对通过，L/R/H 同边界分别60、60、58成功，查询554、555、590。停止扩展。私有归档 47500331 字节，921 文件及索引均校验，云端读回通过。父轮模型与适配器参见 parent.json。

# 061 单卡资源与检查记录

本轮为 20261229-061-bit-rank-v1，起点为 053 → 061 的 OpenVLA-OFT 工作环境，新增独立 Spatial 单套件任务。只允许操作本轮 061。原四套件模型、旧 profile 和历史结果保持原样。当前仅 GPU 单元测试及父输入通过，尚无整模型或闭环成绩。

- 根目录 R 为 /root/autodl-tmp/trajectory-drift-20261107，C 为 /root/autodl-tmp/trajectory-drift-20261107/control/20261229-061-bit-rank-v1。连接用现有 .local/061_remote.py 的固定 known_hosts，端口 40154，运行环境使用 Codex 内置 Python，VLA061_PASSWORD 只在本轮授权的调用进程提供，禁止落盘。身份以 round.json 为准，SSH 主机键 y2DhrdHAWfTCoY9uLz0ve3EzTKYtWNBBWm80QUTOkXg。控制文件 SHA256 为 80ffa271ef590ee0cb17a7665140a0671ab55953e41b91103286258ccd07c868。
- 心跳 36582572-ab89-45ec-8b23-122c504eb6fc，已确认 ACTIVE / 15 分钟，两次实际触发记录见 heartbeat-225758.json 和 heartbeat-231249.json。每次用 get_usage_limits 只读取当前 300 分钟 primary。15% 不扩展，10% 收尾，留 3%。不关闭本机。无授权不得操作其它主机。
- 22:54:14 +08 两项单元测试完成，UTC 秒 1798556054。单次空闲保护进程 2334 已 dry-run 启动，期限 1798557854 即北京时间 23:24:14。仅在 GPU 空闲且无后续工作时停止本轮下载进程组并保留断点、调用 qvla.infra.lifecycle.native_shutdown，仅 dry-run 不代表关机。正常结束或门限到达需先本轮归档和尝试 Git，获取 execute=true 回执，暂停本轮心跳。若下次检查晚于期限，应提前完成归档并保留真实关机回执，不得因 SSH 不通推断已关机。
- 入场检查只读 date、hostname、nvidia-smi、df、C 下的 idle-bound.json、STOP_NEW_GPU、*.exit、必要进程和下载汇总（du -sb 可能因稀疏文件失真，使用 du -sB1 spatial、剩余 .aria2 数、ranged.log 仅完成标志）。不读取逐回合。下载由 1532 负责，目标 pinned revision 6d0231af0e48c5985f1ff86908f4674b84bc049b，必须全部完成并与历史完整 checkpoint_identity 对齐。不可用四套件权重替代。若超时保留 .aria2 和原件，新轮只续缺口。
- 下载成功后核对 GPU 空闲/盘 >=12GiB、新鲜额度、主机和完整模型 SHA，时间足够才用 C/bind.py 的 start("teacher01","teacher_replay.py",[],"inputs-gate.json",quota) 注册唯一的同输入教师复核。quota 采用当次 primary 对象外加 time 为实际观测 UTC 秒。设 R 为上述根并使用 $R/envs/oft/bin/python，在 C 下执行。用独立授权绑定、核验入口及源码、按后续真实 GPU 活动交接空闲保护。任何未通过的 teacher 或 checkpoint 不放行后续。
- 原 046 训练包 d0956ebefb3adb03d5b4b1cb057c5281e208b54a4b946b4cd109f1dd9121bf39 私库已校验，C/inputs.tar.gz 为选择性恢复（90419065 字节）。parent_check 初次解包时 Python 路径未刷新，第二个进程原校验通过。原 046 归档没包含冻结 AWQ 两份 profile。先找 SHA 匹配的历史材料，确实无法恢复才独立重新标定对照，统一校准来源、语言 G64、固定 DINO W2/G64、SigLIP W2/G128、A16 和裁剪规则，禁用 holdout。新底座不可直接继承旧适配器。按任务卡门禁顺序 N P L 后 R H，不重复旧实验。
- 已备份本轮小包 C/prep-v1.tar.gz 及本机 .local/bit-rank-prep-v1.tar.gz，37981 B，SHA 9c81895a513c9af13728711359cfe21e659f0e33fe1fcf69b83f58e84b8f3971，28 份材料逐文件核验。原始日志留私有，新增代码 scripts/bit_rank_pilot_v1，汇总/证据在本目录；收尾按约定一次性同步指定变更，避免带入其他未提交内容。
### 空闲期限前的恢复点

23:12:49 实测三片权重尚在下载，GPU 无计算进程。未放行 BF16 教师重放。下一次常规检查晚于空闲保护期限，本次预先备份。已实测 37,981 字节增量私有上传并完整下载核验，见 private-restore.json。仅包含预检源码、控制材料、状态和两项算子数据。7B 权重由公开固定 revision 恢复，训练父包保留私有 SHA 引用。没有新模型或新轨迹。

本机一次性只读事件接收已建立，.local/bit-rank-receipt-ready.json 记录控制端 PID。下次优先核验 .local/bit-rank-shutdown-receipt.json 和 .local/bit-rank-idle-recovery.json 或 .local/bit-rank-idle-skip.json。必须核对时间、主机和原生请求，不得用断连推断已停机或停费。

### 本轮已终止

北京时间 23:24:14，本轮 GPU 空闲保护到期。关机前 GPU 空闲检查通过，原生请求 execute=true，supervisor 762，主机及程序哈希与 dry-run 相符。见 shutdown-receipt.json 和 idle-recovery.json。未独立核验平台 OFF 或计费。23:27 心跳读取的是事件回执，未重连或重启服务器。Windows 保持开启。

四个 Spatial 权重分片均已列出，目录快照未见 .aria2 文件。未取得全模型 SHA 通过证据。下次授权后先在旧控制目录的 spatial 子目录核对 22 项文件清单与历史 checkpoint_identity，再独立注册新轮。只修复不匹配项，先过 BF16 教师复核再开展其他模型测试。不得复用本轮授权、进程和保护器。算子实验不用重跑。

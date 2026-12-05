# Cost-event C-only DSRL

本实现验证全链路无语义阶段的 Cost-event 能否迁移到 DSRL 噪声动作空间。来源为 Dense `cost-event-semantic-free-261126`：只复用全局幅度标定和重新计算的固定 M=740.2423438137847；noise actor/C 从头初始化，不进行 offline 训练，不加载旧V/Q/C。

`learner.cost_event` 显式选择 C-only learner。未填写该项时，原 DSRL 的 SAC/Robometer 路径保持原有行为。模型仍用 DSRL 的 transformer 和 H50×32 噪声动作；机械臂执行 DSRL 噪声解码结果，夹爪取同观测/前缀的冻结 VLA 高斯分支，沿用 prefix5/H8 RTC。输入仅state14、左腕DINO384、VLM2048、RTC前缀71，actor/C均不接收phase。无阶段分类器、阶段服务或逐帧阶段标注，不引入 Dense 残差、stride4 融合或 EMA。

## 成本与更新

- 原始双臂 VR 请求按各臂六个运动关节取 L∞ 幅度，排除夹爪；各臂通过同一全局百分位曲线，再取 `r=1-(1-p_left)*(1-p_right)`，不读取阶段标签。
- 每步成本为 `r/M`，M绑定 Dense 当前 offline-max 来源配置及SHA，在 online 期间固定；失败终点项为1。没有 `3*N_k` 或 `N_event`。
- 正成本后连续8个确认零成本步在第8步后切段，这8步属于前段。MC到事件边界或明确回合终点；固定8个真实控制步的SARSA使用事实后继噪声；边界上停止自举。真实失败与事件边界重合时保留失败1。
- 未知成本及源时钟断点重置事件检测知识；不把缺失成本当零，不跨源断点累计或自举。MC/TD各自保留有效性，二者都有效时混合0.5，否则只使用已知监督。部分尾段可以贡献MC，但不伪装完整H8 TD。
- 配置`learner.cost_event.sampling={"kind":"online_autonomous_success_1to1_v1","empty_success":"online"}`启用两个独立ReplayBuffer：online池含全部合法在线回合；autonomous-success池额外收人工整回合成功且每个已发布步无human_active、原始VR修正全零的回合。batch64固定各32条，两池内均为原始回合等权、回合内合法H8均匀有放回；成功池为空先64条online。actor与C分别按同一比例采样，只最小化C，无任务Q、entropy、KL或Priority。未配置sampling的历史Cost-event继续单池采样。
- 尾段只提供MC事实；只有完整且监督合法的非重叠H8参与窗口采样、入训门槛和更新credit，不能用部分尾段增加训练预算。
- Credit 沿用 DenseRL 的累计账本：每个新入库合法 H8 赚取配置 UTD 的 credit，一次实际 C minibatch 更新扣 1；batch 门槛前、暂时无可训练样本及总步数上限处的余额均保留。自主成功副本不重复赚取credit或增加warmup样本计数；两池独立保留容量，online淘汰不会同步清空成功池。账本随模型、Adam、两个replay、RNG 原子保存，恢复核对累计扣款与 C 更新数；已接收回合 ID 禁止重复入库。记录 earned/consumed/remaining 和 realized UTD，容量淘汰不回收已赚取的 credit。
- 新Gaussian采集warmup至少256个完整已入库转移，并等待C达到500次更新；此后每2次critic更新一次actor。UTD和正式预算只来自本轮普通配置。warmup、回合内actor冻结及回合边界同步均保留真实采集RNG。
- `process.probe_cost_event --config ...` 用录制观测核验冻结VLA、prefix0/prefix5及完整RTC延迟；`process.benchmark_dsrl --config ...` 支持GPU或CPU上的两次合成C/actor更新与保存恢复。预检样本、权重和credit只在debug使用，不能进入正式online初始化。

## 执行链路

1. `process.check_cost_event_reference --config ...`：只读核验来源配置、固定M及成本单位。
2. `process.serve_frozen_vla --config ...`：保持既有冻结VLA、图像处理与噪声接口，仅使用VLA的loopback端口。
3. `process.online_dsrl --config ...`：C-only后台接线、保存后标注和独立learner；`process.start_dsrl_client --config ...`启动配套客户端。DEVICE选VR，Setup/START仍由操作者执行。

客户端复用 DenseH8Vr，直接记录原始修正和自主动作，不从执行差值反推VR请求。只有实际发布确认后才提交事实；噪声执行器通过显式自主→实际动作映射推进。Native继续保存三路视频与动作；成本事实只需原始VR修正、状态、动作、精确源时钟和发布确认，不再额外保存供阶段标注使用的三路逐步像素和五步历史。评分且Native保存成功后，CPU成本标注队列直接计算全局r/M、构造目标并投递learner，不调用模型或奖励服务。

原20条base+VR不含DSRL噪声标签，旧DSRL数据也不含本轮成本事实，二者都不进入新噪声C训练。B丢弃、保存失败、源恢复与未知事实沿用DSRL的原有处理。

## 可观测性与恢复

每500个critic步及预算结束时，固定画前5条已入库回合的C预测、MC/H8 TD及噪声actor变化，写入`outputs/online/val/vis/`，并进入同一个W&B run。源时钟和事实缺口分开作图；噪声RMS不标为物理关节残差，全部为`training_data_not_holdout`。

checkpoint保留actor、C/target、两个Adam、回合与critic/actor计数、原始online replay、独立autonomous-success replay及整回合归类成本监督、rollout和learner各自RNG。恢复核对完整普通配置身份；C-only配置不能作为旧Robometer权重的同配置resume。

本worktree的`.venv`只读引用同一DSRL项目原环境的依赖目录，本地补充matplotlib；原项目环境不变。跨机器复现须按`.manager/env.lock`重建环境并重绑资产和路径，不能只复制这个本地依赖引用。

## 验证边界

CPU模拟验证覆盖成本边界、未知/断点、失败终点、保存后入库、两步优化、精确恢复和图表；客户端fake测试覆盖原始VR请求、发布回执及显式执行映射。它们不代表真实冻结视觉推理吞吐、GPU利用率、真机闭环或策略效果已验收。正式启动前仍需完成本轮GPU/真实模型预检及明确训练和运动审批。

## 局部噪声约束

`learner.noise_selection_config` 显式引用普通 noise_selection.json。每次采集从独立、持续推进的 RNG 抽取 `z0~N(0,I)`，actor 仍提出原生 H50×32 噪声 `za`，实际解码噪声为 `z=z0+s*(za-z0)`；s是同时满足改动RMS和单分量上限的最大不超过1的统一缩放。Gaussian warmup保持z0。机械臂直接使用冻结VLA的原始解码结果，夹爪继续取同观测/前缀的Gaussian分支；不做动作空间裁剪、预算门控、噪声候选解码搜索或运行时Residual对齐。边界数值仅来自该普通配置。

采集记录proposal、Gaussian reference、实际selected noise及其改动范数，replay保存实际selected noise与reference。C继续学习实际噪声的事实MC/H8 SARSA；actor更新时对当前proposal围绕该条实际reference作同一可微投影，再查询C，仍仅最小化C，无额外KL或entropy目标。诊断图也显示投影后的实际策略。旧配置未启用该项时保留原噪声语义。

`process.probe_noise_selection --config ...` 在录制观测上固定模型、RTC前缀和Gaussian reference，只改变noise。Residual预算仅作离线量级参考；报告包含各半径动作差及重复Gaussian误差，不发布机器人命令、不更新模型。噪声范数有明确上限，解码后动作尺度是回放测量结果，不能视为所有观测下的硬动作保证。修订、父checkpoint与保留数据证据见候选首页。

## 录制数据重放适配

`process.replay_cost_event --config ...` 只加载已保存的原生DSRL replay、成本监督与优化器，不连接VLA或机器人。普通配置显式绑定原在线配置、当前在线配置、父checkpoint、实际rollout RNG状态和额外更新预算；`--resume`只恢复相同重放配置。复用正常C/actor更新、双buffer采样和周期诊断，不重新标注成本，不重复入库原回合。

额外C更新记录在checkpoint metadata的`replay_critic_updates`，在线累计credit原样保留。恢复检查`C总更新=online credit已消费+额外replay更新`；后续每个新合法H8仍只按原UTD赚一次credit。日志分别报告在线realized_utd和包含重放的total_realized_utd，checkpoint保留重放来源、独立W&B ID、模型/Adam/两个buffer及learner与rollout RNG。结束产物可直接交给`process.online_dsrl --resume`，在线W&B另用当前执行身份，不拼接旧条件曲线。

## 轨迹条数与更新上限

普通online配置的`trajectories`为整数时限制全部已采集回合数（含排除记录）；为`null`时不设轨迹条数上限。C更新仍受`critic_steps`和真实累计credit约束，解除采集上限不增加credit、不自动重放旧数据，也不解除C步数上限。状态的complete只在有界采集预算或C上限达到、且活动回合与待处理训练均已结束时成立，采集计数不再和合法入库计数混用。

## 最小 SAC 开关

用户最终选择仅开启SAC，不采用此前完整官方超参迁移方案。普通配置`learner.cost_event.algorithm=sac`启用actor熵、自动温度alpha和当前策略TD；同时显式设置`sac.ent_coef=auto`、`train_actor_with_entropy=true`。未设置algorithm的历史配置继续c_only及行为SARSA，不静默改写旧实验。

网络、4 C均值集成、batch64、UTD1、每2次C更新actor、actor起始C500、MC/TD各0.5、gamma1、无critic entropy backup、无KL、原学习率/target_entropy0、双buffer及高斯局部噪声约束全部保持。新版仍是带MC辅助与Cost-event截断的成本版SAC，不宣称等同官方完整基线。

TD从当前actor在next_obs重新采样proposal，再对独立标准Gaussian参考使用同一局部投影；不把记录的下一行为噪声继续用作SAC bootstrap。actor目标为四C均值加alpha*log_prob。log_prob属于归一化proposal，沿用本项目DSRL的chunk维均值约定；不冒充非可逆投影后执行噪声的概率密度。actor/C/TD执行相同噪声投影，不新增物理动作限幅。

温度随actor节奏更新，初始化alpha1，target_entropy和ent_coef_lr来自原普通配置。checkpoint新增log_ent_coef与ent_coef_optimizer并严格要求恢复；原actor/C/target、两个Adam、两个buffer、RNG和credit通过显式来源绑定保留。新增日志为cost_sac_enabled、cost_ent_coef、cost_ent_coef_loss、cost_actor_entropy、cost_actor_c_value和cost_actor_entropy_loss。周期图复用训练TD实现，并在fork_rng中采样，不改变训练RNG。

## 参考条件噪声增量

噪声配置格式`dsrl_reference_conditioned_noise_delta_v1`显式启用增量策略：actor根据原观测和本次Gaussian reference输出归一化增量u，raw delta为`max_delta_abs*u`，实际噪声为`z0+Project(delta)`。投影保持相同RMS/单分量预算，零增量精确还原z0；夹爪继续使用z0分支，不约束解码后的机械臂动作。

参考噪声按H50×32传给actor和C，使用零初始化的32→256投影逐位置加入既有Transformer token；C的该投影随重编码器在四个head间共享。原始replay观测、实际selected noise和Cost标签不变，参考从保存的noise_reference读取；SAC下一状态共用同一份新Gaussian reference构造actor输入、投影及target C输入。log_prob仍属于归一化增量proposal，保持既有chunk平均熵约定。

`replay_cost_event`的显式`initialization`可将原checkpoint派生到该输入结构，只增加零reference投影，按参数名称对应关系保留旧actor/C/target和Adam，新参数的Adam为空。普通初始化配置显式指定匹配种子及温度，温度优化器重新初始化；不是同配置resume，来源与变更写入initialization.json。原online credit不变，额外重放继续独立记账。

`evaluate_noise_replay --config ...`在全部合法H8上报告C/MC、TD误差及共同冻结父C的actor评分，并在绑定的同一批记录观测上对比真实VLA动作方向、误差和动作变化幅度。人工方向只是局部代理目标，全部标记training_data_not_holdout，不推断闭环成功率。配置绑定各模型实际SHA和固定探针，未产生的checkpoint不伪造哈希。

### Complete actor initialization diagnostic

The matched replay initializer accepts `actor_initialization: fresh`: reconstruct the entire standard noise actor with the configured seed, clear actor Adam, and start its update counter at zero. It preserves C, target C, C Adam, replay facts and online credit. The `preserve` arm retains actor parameters and Adam. Both arms reset SAC temperature and its optimizer identically; C continues to update. This fixed-data diagnostic requires its own approved budget and does not resume robot operation.

### Zero-mean actor and C training from scratch

`recorded_cost_replay_from_scratch_v1` initializes C, target C, actor and Adam independently of the data checkpoint. Explicit `actor_initialization: zero_delta_mean` zeros only the actor mean output layer; SAC log-std and stochastic sampling remain unchanged. Deterministic delta is initially zero; stochastic delta is not. Imported recorded facts earn no online credit; all new steps are explicit replay updates. The data checkpoint remains immutable. Human action evaluation can use factual `executed_action` on human-active source steps without budget clipping, alongside the preserved historical bounded-target protocol.


## HIL 噪声标签与重建 RTC 队列

`dsrl-hil-noise-261202` 只引用已入库63条DSRL回合。原始决策发生于源步s，五步前缀已承诺，新噪声执行块为s+5到s+12，而RL转移仍为s到s+8。离线教师视图用实际执行臂动作重建s到s+4的当前队列、s+8到s+12的后继队列，在同一图像/state/DINO/VLM上下文下反解新块实际臂动作。队列显式标记`dsrl_factual_teacher_rtc_queue_v1`，不是当时原策略真实记录的未修正队列。夹爪队列表示与冻结VLA分支保留。原MC/TD成本、quiet8边界及失败项不改写。

`process.prepare_hil_noise --config` 读取原始反馈、转移、chunk和录制视频，输出教师当前/后继队列及受干预计划窗口。完整同源前缀与新块窗口最多13步；回合尾部只监督已有实际执行的新块行，其他行用模型完成并显式mask，不称为人类动作。相机只能从有损录制按时间重建，时间误差门槛与原噪声解码重放误差均显式配置。

`process.invert_hil_noise --config` 用同一冻结模型/观察、前缀和10步Euler时钟，先反向固定点求解，再按预算仅优化噪声张量；正向误差决定标签是否通过。教师噪声不投影、不因超出自主范围排除。`process.replay_cost_event --config` 的`hil_data`必须绑定准确父checkpoint与标签manifest SHA，替换教师动作并重建两个状态的RTC特征；拟合不合格窗口从两池排除，原始事实保留。

online池收所有合法视图；demo池额外收经校验的HIL计划视图，含失败回合。每池均匀抽转移，各取batch的一半；副本不赚credit。actor仍由成本版SAC更新，教师噪声通过C提供间接信号；未新增BC损失。actor训练/执行保留原噪声RMS与单分量约束。C、target C、actor和Adam重新初始化；actor确定性均值delta0，随机方差沿用。数据/反解准备不是正式训练或真实运动批准。

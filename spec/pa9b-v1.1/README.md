# AmphionLive-9B 双工训练实验版 v1.1

这组材料用于核对训练协议和语言模型缓存。未附语音、9B 权重、训练器或真实执行接口。配置是实验清单，不能直接传给官方服务。v1.0 的独立小解码器及 S0 至 S6 配置不再作为首轮主线。

## 1　协议检查

在解压目录运行 `python3 validate.py`。仅需标准库。recipe.json 更新为 M0 至 M3。episodes.jsonl 沿用 v1.0 中的 10 个轨迹、20 个关键帧和原有确认规则。脚本另造 7 个错误用例。所有时延均为示例，省略的帧没有标签。annotation_only、expected、evidence_ms 和未来 events 不能传给模型。

## 2　缩小版 Qwen3.5 状态隔离测试

脚本只在 CPU 上随机初始化一个四层文本模型，使用普通 PyTorch 路径。复现实测环境为 Python 3.13、torch 2.10.0 和 transformers 5.14.1。使用独立虚拟环境安装依赖后运行。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.10.0 transformers==5.14.1 numpy==2.5.5
HF_HUB_OFFLINE=1 .venv/bin/python probe.py
```

results.json 是本地输出。shallow 测试普通浅拷贝。layers_only 还为每层创建新壳，仍共享内部张量。private_linear 仅在这个版本的 DynamicLayer 允许只读共享旧 KV 引用，另复制全部可变线性状态。independent 使用完整独立副本作对照。主线与分支输出差值均与各自未分叉重放比较。脚本还检查批量与流式前向的误差和只用参数分支监督时的低秩梯度。

这些路径不可直接套用到原生静态缓存和 GPU 图。未实现分页写时复制，也未测实际的参数生成延迟。使用原生 9B 验证时，各参数行需另有融合历史、写槽、RoPE 偏移和独立作业版本，禁用用户音频与播放推进。先以完整快照建立参考，后续如有必要才优化共享。更换 Transformers 版本后必须重新检查各层的更新机制。

## 3　主实验要补的日志

按会话、任务、版本和物理帧保存 evidence_sample、last_consumed_sample、feature_ready、main_done、decision、local_fence、worker_start、worker_end、dispatch、effect、cancel_ack、playback_start、playback_end。仿真器拥有的事后真值不能作为模型输入。隔离实验中屏蔽回包，端到端实验则在实际到达时插入。

实验一固定触发帧和 128 token 参数，比较串行与独立状态。实验二再打开已训练的目标选择与事务动作。实验三拆出 80 ms 前端效果。每项同时检查未干预的其他任务、附和误停和整轮完成率。

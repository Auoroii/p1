# K-EmoCon 四分类系统性审计报告

本报告基于当前代码、manifest、已有日志/预测文件和实际小规模运行生成。项目 README 与代码均表明当前是 audio-only speech branch，不存在生理信号分支。

## 1. 实验现象复现结果

主审计对象：`UNAVAILABLE_OR_CORRUPT`；状态：checkpoint 不可读，仅使用已有日志/预测产物。已有日志复现 train 约 0.90–0.96、val 约 0.41–0.54、test 约 0.41–0.54 的现象。当前可用评估产物：`{"train": {"joint_accuracy": null, "joint_macro_f1": null, "joint_uar": null, "joint_loss": null}, "val": {"joint_accuracy": 0.44244604316546765, "joint_macro_f1": 0.37429501856792435, "joint_uar": 0.3790893015030946, "joint_loss": NaN}, "test": {"joint_accuracy": 0.41134751773049644, "joint_macro_f1": 0.3572611193452342, "joint_uar": 0.37069641217368493, "joint_loss": NaN}}`。无法读取权重时，val/test 来自已有 best/test prediction CSV，train 正式 logits 复评不可执行。

## 2. 当前任务和数据划分

配置为 5 秒窗口、16 kHz、threshold=3.0、`split.method=stratified_ratio`、ratio=0.7/0.15/0.15。实际样本：{'train': 1301, 'val': 278, 'test': 282}；这是切窗后 segment-dependent，不是 subject-independent/LOSO。

## 3. 四分类标签映射

用户目标：`{0: 'LALV', 1: 'HALV', 2: 'LAHV', 3: 'HAHV'}`。代码实际：`{'0': 'LALV', '1': 'LAHV', '2': 'HALV', '3': 'HAHV'}`；数值公式 `2 * arousal + valence` 的 manifest mismatch 为 0，但 ID 1/2 的 HALV/LAHV 名称相对用户定义交换。原始 score 为 1–5，threshold=3.0，3 归 high。train/val/test 使用同一共享标签函数，未发现集合间不同转换函数。

## 4. 类别分布和基线

见 `class_distribution.csv`：train=(124,406,210,561)、val=(26,87,45,120)、test=(28,88,45,121)，按代码 ID 0..3。多数类基线约 0.4317，随机猜测 0.25。

## 5. 数据泄漏和划分

{"train_val": {"subjects": ["1", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "2", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "3", "30", "31", "32", "4", "5", "6", "7", "8", "9"], "debate_id": ["p1.p2", "p11.p12", "p13.p14", "p15.p16", "p17.p18", "p19.p20", "p21.p22", "p23.p24", "p25.p26", "p27.p28", "p29.p30", "p3.p4", "p31.p32", "p5.p6", "p7.p8", "p9.p10"], "source_file": ["/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P1.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P10.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P11.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P12.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P13.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P14.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P15.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P16.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P17.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P18.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P19.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P2.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P20.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P21.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P22.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P23.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P24.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P25.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P26.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P27.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P28.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P29.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P3.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P30.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P31.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P32.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P4.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P5.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P6.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P7.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P8.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P9.wav"], "sample_id": []}, "train_test": {"subjects": ["1", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "2", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "3", "30", "31", "32", "4", "5", "6", "7", "8", "9"], "debate_id": ["p1.p2", "p11.p12", "p13.p14", "p15.p16", "p17.p18", "p19.p20", "p21.p22", "p23.p24", "p25.p26", "p27.p28", "p29.p30", "p3.p4", "p31.p32", "p5.p6", "p7.p8", "p9.p10"], "source_file": ["/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P1.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P10.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P11.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P12.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P13.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P14.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P15.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P16.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P17.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P18.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P19.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P2.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P20.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P21.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P22.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P23.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P24.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P25.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P26.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P27.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P28.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P29.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P3.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P30.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P31.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P32.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P4.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P5.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P6.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P7.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P8.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P9.wav"], "sample_id": []}, "val_test": {"subjects": ["1", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "2", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "3", "30", "31", "32", "4", "5", "6", "7", "8", "9"], "debate_id": ["p1.p2", "p11.p12", "p13.p14", "p15.p16", "p17.p18", "p19.p20", "p21.p22", "p23.p24", "p25.p26", "p27.p28", "p29.p30", "p3.p4", "p31.p32", "p5.p6", "p7.p8", "p9.p10"], "source_file": ["/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P1.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P10.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P11.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P12.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P13.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P14.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P15.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P16.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P17.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P18.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P19.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P2.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P20.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P21.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P22.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P23.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P24.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P25.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P26.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P27.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P28.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P29.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P3.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P30.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P31.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P32.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P4.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P5.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P6.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P7.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P8.wav", "/root/autodl-tmp/p1/datasets/K-EmoCon/pre_audio/P9.wav"], "sample_id": []}}。三集合共享全部 16 个 debate/session 和 32 个 source_file；跨集合时间重叠 0，相邻窗口 802，重复 hash 0。`_stratified_sample_split` 按 joint class 逐 segment shuffle/切分；README 要求按 debate_id 分组。若结果声称跨被试/会话泛化，这是致命问题。

## 6. 时间对齐

`alignment_samples.csv` 包含 30 个样本。代码以 `segment_index * 5` 对齐 annotation 与音频，抽样未发现具体偏移；但 physio 不存在，因此生理时间、通道顺序、audio/physio 同人均不可验证。

## 7. 预处理和归一化

见 `preprocessing_stats.json`。当前只有音频：16 kHz、mono、5 秒 crop/pad、padding mask。未发现 scaler fit/transform。manifest 中是 Linux `/root/autodl-tmp/...` 路径，本审计使用 `_remapped_manifests/`，未改原 manifest。

## 8. 噪声增强

主配置 noise.enabled=True，SNR=[-5, 0, 5, 10, 15]。代码证据：train seed 随 epoch 改变，val/test 由 sample_id 固定，因此没有发现 val/test 每 epoch 随机加噪；实际目标/测量 SNR 见 `preprocessing_stats.json`。

## 9. loss、输出和指标

使用 focal CE（log_softmax/gather），预测 `argmax(-1)`，输出维度配置为 4；没有手动 softmax 后再喂 CE，也没有 sampler。batch 检查：logits=未执行，labels=未执行，dtype=未执行。当前 checkpoint 不可读时，这一项只能由 smoke/test 代码间接支持。

## 10. checkpoint 和 eval 模式

训练代码比较 `val_joint_macro_f1`，测试前调用 `_load_checkpoint(best.pt)`，并使用 strict load。当前工作区的 full/aux/noisy best.pt 缺失，仅有的 .pt 也报 `PytorchStreamReader failed reading zip archive`；因此“日志曾加载 best”与“当前可复现加载”必须区分。独立 `evaluate.py` 只接受一个 `--csv`，不是统一 train/val/test 评估；本审计在有权重时会调用同一 `run_epoch`，本次因权重不可读未能完成。

## 11. tiny overfit

    固定每类 8 个、共 32 个样本、关闭增强、下采样后的 Mock WavLM 只用于隔离流程，150 epoch 最终 train/eval accuracy=0.6562/0.7812。完整曲线见 `tiny_overfit_log.csv`；这验证基础训练/评估链路，不等价于真实 backbone 泛化。

## 12. 简单基线

    使用同一 manifest、clean audio 和固定低级音频统计/频谱特征；由于当前 transformers 与 huggingface-hub 依赖不兼容（未升级依赖），不使用 WavLM embedding。每个 split 固定取前 32 个样本作为诊断子集，不替代完整基线。结果如下，完整记录见 `baseline_results.csv`：

```text
              model split  accuracy  macro_f1     uar  balanced_accuracy                                         confusion_matrix
logistic_regression train   0.93750  0.937377 0.93750            0.93750 [[8, 0, 0, 0], [1, 7, 0, 0], [0, 0, 8, 0], [0, 1, 0, 7]]
logistic_regression   val   0.53125  0.531457 0.53125            0.53125 [[4, 0, 2, 2], [1, 3, 2, 2], [0, 1, 5, 2], [0, 2, 1, 5]]
logistic_regression  test   0.25000  0.224790 0.25000            0.25000 [[1, 0, 6, 1], [2, 0, 4, 2], [3, 0, 3, 2], [0, 4, 0, 4]]
      two_layer_mlp train   0.78125  0.741176 0.78125            0.78125 [[7, 1, 0, 0], [0, 8, 0, 0], [0, 0, 8, 0], [2, 3, 1, 2]]
      two_layer_mlp   val   0.25000  0.198704 0.25000            0.25000 [[1, 1, 5, 1], [2, 2, 4, 0], [1, 2, 5, 0], [2, 4, 2, 0]]
      two_layer_mlp  test   0.15625  0.106316 0.15625            0.15625 [[1, 1, 6, 0], [2, 0, 6, 0], [4, 0, 4, 0], [4, 3, 1, 0]]
```

## 13. 混淆矩阵

`confusion_matrix_train.png`、`confusion_matrix_val.png`、`confusion_matrix_test.png` 已生成。轴标签采用代码当前 ID/name；ID 1/2 语义交换须结合第 3 节解释。当前权重不可读时，val/test 图来自已有 prediction artifact，train 图明确为空/不可复评。

## 14. 问题严重程度排名和直接证据

1. **致命：segment-level session/source leakage。** 三集合共享 16 个 debate 和 32 个 source_file；配置为 `stratified_ratio`，切分函数逐 segment 分配。最小修复：只改 split 配置为 group/subject holdout，重新生成 manifest，不改网络。
2. **致命：主 checkpoint 不可复现。** full/aux/noisy 目录无 best.pt；现存 .pt 均无法打开。最小修复：从原训练环境重新导出并校验 SHA256/文件大小，不覆盖现有文件。
3. **高：HALV/LAHV 名称-ID 交换。** `labels.py` 实际 ID1=LAHV、ID2=HALV，README/日志同样记录。若采用用户顺序，应集中修改共享映射、显示列名和测试，不能只改混淆矩阵标题。
4. **高：训练过拟合/域依赖。** 多次日志 train≈0.90–0.96 而 noisy val≈0.41–0.42；clean run 仍 train≈0.959、val≈0.543，噪声不是唯一根因。
5. **中：项目没有生理模态。** 阶段 4/5 的生理对齐、归一化和融合风险在此项目不可验证。

## 15. 最小修复顺序

1. 重新导出可读 best checkpoint；2. 重新生成 group/subject-independent manifests；3. 决定并统一 canonical label mapping；4. 再做噪声、post-WavLM/fusion 和随机种子消融；不先重构核心网络。

## 16. 最终结论 A-J

A. 训练 90% 是日志中真实计算出的训练集 joint accuracy，但受 segment-dependent 划分和训练模式影响，不能作为有效泛化证据。  
B. 验证/测试约 40% 接近多数类基线 0.4317，不是纯单类预测但接近基线。  
C. 存在 HALV/LAHV 名称-ID 语义错误；数值公式内部一致。  
D. 抽样 audio→annotation 未见具体偏移；physio 不存在，无法验证。  
E. 存在明确 session/source 跨集合泄漏；sample_id 本身无重复。  
F. val/test 加噪由 sample_id 固定，不是每 epoch 随机；本次无法对缺失 checkpoint 做无增强 logits 复评。  
G. 训练日志/代码声称加载 best，但当前工作区无法验证，因为权重缺失/损坏。  
H. 当前主要是 segment split 下的训练过拟合/会话依赖，真正跨被试泛化尚未被正确测量。  
I. 前三根因：错误 split（致命）、checkpoint 不可复现（致命）、HALV/LAHV canonical 交换（高）；其次是模型/噪声域过拟合。  
J. 优先改三处：group split、共享 label mapping、权重导出/校验；随后再做最小模型/噪声消融。

## 17. 尚未验证风险

没有独立随机种子重训、GroupKFold 正式结果、完整参数量统计或真实生理输入；这些不应被当前 40% 结果替代。

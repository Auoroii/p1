# Noise-conditioned speech emotion branch

This project keeps the WavLM encoder, noise-conditioning module, FiLM blocks, temporal attention, hierarchical layer fusion, and joint/noise/SNR heads. It does not include a physiological branch, cross-modal fusion, dual-view training, or a speech-confidence module. The model receives artificially noised speech at training and inference time.

## K-EmoCon 使用方法

K-EmoCon 需要用户自行获得并解压。原始音频是双人辩论录音，一个 `p<X>.p<Y>.wav` 文件包含两位参与者的声音；立体声声道不能被默认解释为两位参与者。因此，不能把同一段完整音频复制两份，分别贴上参与者 X/Y 的情感标签。正式实验使用 `speaker_activity.csv` 将目标参与者的语音活动与标签对齐。

推荐配置文件为 `configs/kemocon_wavlm_dyad_cv.yaml`，其中 `dataset.audio_dir`、`dataset.annotation_root`、`dataset.metadata_dir`、噪声目录和 `speaker_filter.activity_csv` 都可以显式修改。代码也能识别数据集位于 `K-EmoCon/raw/` 下的情况；旧配置继续保留用于复现实验，但不应用来汇报说话人独立结果。

当前公开数据目录中的外部标注通常位于 `emotion_annotations/external_annotations/`，文件名为 `P<pid>.R1.csv` 到 `P<pid>.R5.csv`。选择 `annotation_perspective: external` 时，程序会聚合这些 reviewer 文件；选择 `annotation_perspective: mean_three` 时，会按共同的 `seconds` 对齐并平均 self、partner 和 external 三种视角后再生成分类标签。如果存在 `aggregated_external_annotations/P<pid>.external.csv`，则优先使用该文件。若没有分离后的 `pre_audio`，正式目标说话人实验需要另外提供真实的 `speaker_activity.csv`，不能用双声道编号代替。

如果存在 `pre_audio/P<pid>.wav`，配置中的 `speaker_filter.use_separated_audio: true` 会优先使用这些已经按参与者分离、保留原时间轴的单声道语音。程序根据目标和伙伴分离轨道的短时能量计算说话比例，此时不需要 `speaker_activity.csv`；原始 `debate_audios` 仍用于数据审计和时长计算。

说话人活动文件格式：

```csv
debate_id,start_sec,end_sec,speaker_pid
p1.p2,0.30,3.70,1
p1.p2,4.10,7.80,2
```

同一时间区间可以有多名说话人，表示重叠说话。默认保留 `target_speech_ratio >= 0.60` 且 `partner_speech_ratio <= 0.20` 的 5 秒窗口。`self`、`partner` 和 `external` 分别读取 `P<pid>.self.csv`、`P<pid>.partner.csv` 和 `P<pid>.external.csv`；一次运行只使用一种视角。标注按 5 秒非重叠窗口对齐：第 i 条有效记录对应 `[i*5, (i+1)*5)`，音频窗口数为 `floor(duration/5)`。标注过长时保留末尾窗口数，标注过短时只使用现有记录。空值、`x/X`、非数值和不在 1–5 的值跳过。原始分数保留在 `arousal_raw`/`valence_raw`，1、2 映射为 0，3、4、5 映射为 1。

正式结果使用 `configs/kemocon_wavlm_dyad_cv.yaml` 的确定性五折分配。首次 `prepare_kemocon.py` 会针对当前标签视角，在整场 `debate_id` 层面平衡样本量和四类标签，并将实际 A-E 映射写入 `resolved_dyad_fold_mapping.json` 与 `all.csv`；后续模型、消融和种子都复用这份 manifest，不重新划分。一次辩论、其两名说话人和全部 5 秒片段只能属于一个折。五次轮转依次令 A-E 为测试折、下一个折为验证折、其余三折为训练折，因此同时满足 speaker-independent 与 session/dyad-independent。训练集动态选择噪声文件、噪声起点和 SNR；验证/测试根据 `sample_id` 和当前随机种子确定性加噪。

运行顺序：

```bash
python inspect_kemocon.py --config configs/kemocon_wavlm_dyad_cv.yaml
python prepare_kemocon.py --config configs/kemocon_wavlm_dyad_cv.yaml

# 先只生成并审计五个划分，不训练
python cross_validate.py --config configs/kemocon_wavlm_dyad_cv.yaml --dry-run

# 正式实验：5 folds x 3 seeds = 15 次训练
python cross_validate.py --config configs/kemocon_wavlm_dyad_cv.yaml

# 快速检查：只跑一个 seed、一个 fold
python cross_validate.py --config configs/kemocon_wavlm_dyad_cv.yaml --seeds 42 --folds A

python predict.py --checkpoint checkpoints/best.pt --audio example.wav
python predict.py --checkpoint checkpoints/best.pt --audio E:/datasets/K-EmoCon/debate_audios/p1.p2.wav --start-sec 25 --duration-sec 5
```

交叉验证脚本会为每轮写出独立的 manifest 和 checkpoint 目录，并在全部运行结束后生成：

- `fold_metrics.csv`：每个 seed × fold 的 Accuracy、Macro-F1、UAR；
- `oof_predictions_seed_<seed>.csv`：每个样本恰好由未见过它的模型预测一次；
- `seed_oof_metrics.csv` 与 `cv_summary.json`：逐 seed OOF 指标及均值±标准差；
- `speaker_metrics.csv`：逐目标说话人指标；
- `oof_confusion_matrix_seed_<seed>.csv`：固定四类顺序的 OOF 混淆矩阵。

`train.py` 会在创建模型前检查 `sample_id`、`debate_id` 和参与者交集；固定五折模式下还会检查 3/1/1 折结构及每个集合的四类覆盖。类别权重仍然只从当前轮训练 manifest 计算。

若没有 `speaker_activity.csv`，`prepare_kemocon.py` 只生成 `speaker_activity_template.csv` 并停止，不会生成正式训练集。只有显式设置 `speaker_filter.allow_unfiltered_debug: true` 才允许生成未筛选 manifest；此时控制台和 manifest 都标记 `unsafe_mixed_speaker_debug=1`。该模式只能检查代码能否运行，不能作为正式目标说话人情感识别实验，也不伪造说话人身份。

## Legacy CSV mode

The original `configs/default.yaml` remains supported. Its `pre_noised` and `online_mix` CSV formats are unchanged. Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

Run checks with:

```bash
python -m compileall .
python smoke_test.py
pytest -q
```

## 四分类联合情感任务

The project uses a canonical Arousal--Valence joint task with one four-class emotion head:

| ID | Name | Meaning |
|---:|---|---|
| 0 | LALV | Low Arousal, Low Valence |
| 1 | LAHV | Low Arousal, High Valence |
| 2 | HALV | High Arousal, Low Valence |
| 3 | HAHV | High Arousal, High Valence |

The label is always `joint_label = 2 * arousal + valence`, computed after binary thresholding. The model uses a single `joint_head` to directly predict the four classes from the shared 256-dimensional speech representation; the former independent arousal, valence, and legacy quadrant heads have been removed. The remaining `noise_head` and `snr_head` are auxiliary heads.

The default objective is `1.0 * L_joint_focal + 0.05 * L_noise + 0.02 * L_snr`. Balanced joint class weights can be enabled with `loss.use_joint_class_weights`; they are computed from the training manifest only and require all four classes to be present.

Training and evaluation report joint accuracy, Macro-F1, UAR, and fixed-order confusion matrices. Joint results split by SNR and noise category are written under `predictions/`, while confusion matrices are under `confusion_matrices/`.

The best checkpoint is selected by validation joint Macro-F1 by default (`checkpoint.selection_metric: val_joint_macro_f1`). Accuracy, UAR, and joint loss are also supported selection metrics. Noise and SNR losses remain auxiliary training objectives but do not determine the best checkpoint. Test evaluation reloads the selected best checkpoint before computing final metrics.

For a wav2vec 2.0 backbone comparison on K-EmoCon, use `configs/kemocon_wav2vec2.yaml`. It keeps the same split, head, loss, and selection rule as the WavLM experiment and writes results to `checkpoints/kemocon_wav2vec2_clean`.

Old checkpoints without `joint_head` are not valid for four-class evaluation or prediction and require retraining. Resume loading is strict by default; partial loading is available only with the explicit `checkpoint.allow_partial_load: true` setting.

from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from sklearn.metrics import accuracy_score, f1_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
OUTPUT = ROOT / "reports" / "K_EmoCon_实验总结与结果解读.docx"


EXPERIMENTS = [
    ("基础对照", "Full clean", "完整后处理模块；干净语音", "1/kemocon_wavlm_segment_full_clean"),
    ("基础对照", "Full noisy", "完整后处理模块；在线加噪；无辅助损失", "1/kemocon_wavlm_segment_full_noisy"),
    ("基础对照", "Full + aux noisy", "完整后处理模块；噪声/SNR辅助损失", "1/kemocon_wavlm_segment_full_aux_noisy"),
    ("基础对照", "Simple noisy", "关闭全部后处理模块，仅WavLM均值池化分类", "1/kemocon_wavlm_segment_simple_noisy"),
    ("ABCD 消融", "A", "条件调制开；无噪声/SNR辅助损失", "ABCD消融/kemocon_wavlm_segment_full_ablation_a_noisy"),
    ("ABCD 消融", "B", "条件调制开；噪声/SNR辅助损失开", "ABCD消融/kemocon_wavlm_segment_full_ablation_b_noisy"),
    ("ABCD 消融", "C", "关闭噪声条件估计与FiLM；其余后处理模块保留", "ABCD消融/kemocon_wavlm_segment_full_ablation_c_noisy"),
    ("ABCD 消融", "D", "复用B的checkpoint；仅测试时打乱条件向量", "ABCD消融/kemocon_wavlm_segment_full_ablation_d_shuffle_noisy"),
    ("正则化", "Regularized clean", "C结构；dropout=0.3、weight decay=1e-3、早停", "kemocon_wavlm_segment_full_regularized_clean"),
    ("正则化", "Regularized noisy", "C结构；dropout=0.3、weight decay=1e-3、早停", "kemocon_wavlm_segment_full_regularized_noisy"),
    ("容量消融", "Compact regularized noisy", "2个特征块、128维特征；其余同regularized noisy", "kemocon_wavlm_segment_full_compact_regularized_noisy"),
]


def set_font(run, size: float = 10.5, bold: bool = False, color: str | None = None) -> None:
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell(cell, text: str, bold: bool = False, fill: str | None = None) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(str(text))
    set_font(run, 8.5, bold)
    if fill:
        shade(cell, fill)


def add_heading(document: Document, text: str, level: int) -> None:
    paragraph = document.add_heading(level=level)
    run = paragraph.add_run(text)
    set_font(run, 16 if level == 1 else 12, bold=True, color="1F4E79")
    paragraph.paragraph_format.space_before = Pt(10)
    paragraph.paragraph_format.space_after = Pt(5)


def add_paragraph(document: Document, text: str, bold_prefix: str | None = None) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(4)
    if bold_prefix and text.startswith(bold_prefix):
        prefix = paragraph.add_run(bold_prefix)
        set_font(prefix, 10.5, bold=True)
        rest = paragraph.add_run(text[len(bold_prefix):])
        set_font(rest, 10.5)
    else:
        run = paragraph.add_run(text)
        set_font(run, 10.5)


def add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = True
    for index, header in enumerate(headers):
        set_cell(table.rows[0].cells[index], header, bold=True, fill="D9EAF7")
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            set_cell(cells[index], value)
    document.add_paragraph()


def load_metrics(relative: str) -> dict[str, object]:
    root = CHECKPOINTS / relative
    metrics_path = root / "metrics.csv"
    prediction_path = root / "predictions" / "test_predictions.csv"
    if not prediction_path.exists():
        prediction_path = root / "test_predictions.csv"
    predictions = pd.read_csv(prediction_path)
    result: dict[str, object] = {
        "test_acc": 100 * accuracy_score(predictions.joint_true, predictions.joint_pred),
        "test_f1": 100 * f1_score(predictions.joint_true, predictions.joint_pred, average="macro"),
        "test_uar": 100 * recall_score(predictions.joint_true, predictions.joint_pred, average="macro", zero_division=0),
        "test_n": len(predictions),
    }
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        best = metrics.loc[metrics.val_joint_macro_f1.idxmax()]
        last = metrics.iloc[-1]
        result.update(
            {
                "epochs": len(metrics),
                "best_epoch": int(best.epoch),
                "best_train_f1": 100 * float(best.train_joint_macro_f1),
                "best_val_acc": 100 * float(best.val_joint_accuracy),
                "best_val_f1": 100 * float(best.val_joint_macro_f1),
                "best_val_uar": 100 * float(best.val_joint_uar),
                "last_train_f1": 100 * float(last.train_joint_macro_f1),
                "last_val_f1": 100 * float(last.val_joint_macro_f1),
            }
        )
    return result


def pct(value: object | None) -> str:
    return "—" if value is None else f"{float(value):.2f}"


def make_document() -> None:
    results = {name: load_metrics(path) for _, name, _, path in EXPERIMENTS}
    manifests = {name: pd.read_csv(ROOT / "data" / "kemocon" / "manifests" / f"{name}.csv") for name in ("train", "val", "test")}

    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.top_margin = section.bottom_margin = Cm(1.5)
    section.left_margin = section.right_margin = Cm(1.6)
    styles = document.styles
    styles["Normal"].font.name = "Microsoft YaHei"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    styles["Normal"].font.size = Pt(10.5)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("K-EmoCon 语音情感识别实验总结与结果解读")
    set_font(run, 20, bold=True, color="17365D")
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("实验设置、消融结果、过拟合诊断与汇报建议")
    set_font(run, 11, color="666666")

    add_heading(document, "1. 汇报摘要", 1)
    add_paragraph(document, "本项目在 K-EmoCon 上进行四分类语音情感识别：LALV、LAHV、HALV、HAHV。最佳干净语音结果为 Full clean（Test Macro-F1=49.33%）；最佳带噪 Macro-F1 为 C 组（关闭噪声条件估计与 FiLM，Test Macro-F1=38.50%）；最佳带噪 UAR 为 Regularized noisy（41.04%）。")
    add_paragraph(document, "现有结果表明：人工加噪会显著降低性能；噪声/SNR 辅助任务能够学习噪声属性，但没有稳定改善情感识别；过度压缩分类头会造成明显欠拟合。")

    add_heading(document, "2. 数据、标签与评估设置", 1)
    data_rows = []
    label_names = ["LALV", "LAHV", "HALV", "HAHV"]
    for split, table in manifests.items():
        counts = table.joint_label.value_counts().reindex(range(4), fill_value=0).tolist()
        data_rows.append([
            split,
            str(len(table)),
            "/".join(map(str, counts)),
            str(table.target_pid.nunique()),
            str(table.debate_id.nunique()),
        ])
    add_table(document, ["集合", "样本数", "四类样本数（0/1/2/3）", "目标说话人数", "辩论场数"], data_rows)
    add_paragraph(document, "标签定义：0=LALV，1=LAHV，2=HALV，3=HAHV；联合标签公式为 joint_label = 2 × arousal + valence。已核验三个集合中标签公式不一致数为 0。")
    add_paragraph(document, "输入与划分：16 kHz 单声道、每条 5 秒；使用分离后的目标说话人音频，并保留 target_speech_ratio≥0.60、partner_speech_ratio≤0.20 的片段。当前为按 segment 的分层比例划分，因此三个集合共享说话人和辩论场；结果应解释为同一批参与者内的片段泛化，而非跨被试泛化。")
    add_paragraph(document, "带噪实验：训练每个 epoch 变换噪声；验证和测试按 sample_id 固定噪声/SNR。噪声类别为 babble、f16、factory1、hfchannel、volvo，SNR 为 -5/0/5/10/15 dB。")

    add_heading(document, "3. 训练设置与指标说明", 1)
    add_paragraph(document, "主模型为冻结的 WavLM-base-plus，加后处理特征块、时间注意力与层融合；默认使用类别加权 focal loss，按验证集 Macro-F1 选择 best checkpoint，再对测试集一次性评估。")
    add_paragraph(document, "汇报时应以 Macro-F1 和 UAR 为主。原因是测试集四类数量为 28/88/45/121，HAHV 占比约 42.9%，单独报告 Accuracy 容易被多数类影响。")

    add_heading(document, "4. 全部实验结果", 1)
    rows: list[list[str]] = []
    for group, name, setting, _ in EXPERIMENTS:
        item = results[name]
        rows.append([
            group,
            name,
            str(item.get("best_epoch", "—")),
            pct(item.get("best_train_f1")),
            pct(item.get("best_val_f1")),
            pct(item.get("test_acc")),
            pct(item.get("test_f1")),
            pct(item.get("test_uar")),
        ])
    add_table(document, ["分组", "实验", "最佳轮", "最佳训练F1", "最佳验证F1", "测试Acc", "测试Macro-F1", "测试UAR"], rows)
    add_paragraph(document, "说明：D 为 evaluation-only 实验，复用 B 的模型，仅在测试时将条件向量循环错配，因此没有独立训练轮数和验证指标。")

    add_heading(document, "5. 基础实验解读", 1)
    clean = results["Full clean"]
    noisy = results["Full noisy"]
    add_paragraph(document, f"干净语音到带噪语音：Test Macro-F1 从 {clean['test_f1']:.2f}% 降至 {noisy['test_f1']:.2f}%，下降 {clean['test_f1'] - noisy['test_f1']:.2f} 个百分点；UAR 从 {clean['test_uar']:.2f}% 降至 {noisy['test_uar']:.2f}%。噪声鲁棒性是当前主要性能瓶颈。")
    add_paragraph(document, "Simple noisy 的 Test Macro-F1 仅 23.07%，说明完全移除后处理特征块、注意力和层融合会严重损失情感判别能力；因此不能简单把模型缩为 WavLM 均值池化分类器。")
    add_paragraph(document, "Full + aux noisy 的 F1=35.73%，低于无辅助损失的 Full noisy（36.77%）。这说明增加噪声分类与 SNR 回归损失并不自动提升下游情感识别。")

    add_heading(document, "6. ABCD 消融解读", 1)
    a, b, c, d = (results[key] for key in ("A", "B", "C", "D"))
    add_paragraph(document, f"A→B：加入辅助损失后，测试 Accuracy 仅从 {a['test_acc']:.2f}% 变为 {b['test_acc']:.2f}%，但 Macro-F1 从 {a['test_f1']:.2f}% 降至 {b['test_f1']:.2f}%，UAR 从 {a['test_uar']:.2f}% 降至 {b['test_uar']:.2f}%。因此辅助损失没有带来稳定收益。")
    add_paragraph(document, f"A→C：关闭噪声条件估计与 FiLM 后，Macro-F1 从 {a['test_f1']:.2f}% 升至 {c['test_f1']:.2f}%，UAR 从 {a['test_uar']:.2f}% 升至 {c['test_uar']:.2f}%，C 是当前带噪条件下 F1 最优结构。")
    add_paragraph(document, f"B→D：B 的正确噪声条件下 F1={b['test_f1']:.2f}%，而打乱条件向量的 D 为 {d['test_f1']:.2f}%。该单次置换没有造成性能下降，说明当前条件向量虽会影响预测，但尚未显示出“正确噪声条件带来稳定提升”的因果证据。")

    add_heading(document, "7. 正则化与模型容量实验", 1)
    rc, rn, compact = (results[key] for key in ("Regularized clean", "Regularized noisy", "Compact regularized noisy"))
    add_paragraph(document, f"Regularized clean 在最佳轮的训练 F1 为 {rc['best_train_f1']:.2f}%，低于原 Full clean 的 {clean['best_train_f1']:.2f}%，训练拟合被抑制；但测试 F1 由 {clean['test_f1']:.2f}% 降至 {rc['test_f1']:.2f}%。需要注意：该对比还同时关闭了条件模块，因此不能将性能变化全部归因于正则化。")
    add_paragraph(document, f"Regularized noisy 的 UAR={rn['test_uar']:.2f}% 是带噪实验最高，但 F1={rn['test_f1']:.2f}% 略低于 C 的 {c['test_f1']:.2f}%。它改善了类别召回均衡性，但没有提升整体 Macro-F1。")
    add_paragraph(document, f"Compact regularized noisy 将非 encoder 头部参数从约 257 万降至约 43 万（减少 83.22%），但最佳训练 F1 仅 {compact['best_train_f1']:.2f}%、测试 F1 仅 {compact['test_f1']:.2f}%。这属于欠拟合，表明当前任务仍需要较强的后处理表征能力。")

    add_heading(document, "8. 过拟合诊断与当前结论", 1)
    add_paragraph(document, f"原 C 组最佳轮训练/验证 F1 为 {c['best_train_f1']:.2f}% / {c['best_val_f1']:.2f}%，训练结束时为 {c['last_train_f1']:.2f}% / {c['last_val_f1']:.2f}%。后期训练继续提升、验证下降，存在明确过拟合；但 compact 版本说明不能用“无限缩小模型”解决。")
    add_paragraph(document, "当前最合理的结论是：K-EmoCon 的自然语境、阈值化情感标签、类别不均衡和带噪域变化共同限制了泛化。模型容量、正则化、条件模块都会影响结果，但尚未找到可稳定提高带噪 Macro-F1 的单一改动。")
    add_paragraph(document, "建议后续以 C 作为带噪主基线，报告 Full clean 作为干净语音上界；后续优先比较中等强度正则化、加权 CE/label smoothing、轻量语音增强与多随机种子均值±标准差，而不是继续强化辅助噪声任务或大幅缩小头部。")

    add_heading(document, "9. 汇报时的推荐表述", 1)
    add_paragraph(document, "“在 K-EmoCon 自然语音场景中，模型在干净语音条件下达到 49.33% 的测试 Macro-F1；人工噪声会将性能降至约 38.50%。ABCD 消融显示，当前噪声条件估计和噪声/SNR 辅助监督尚未带来稳定增益；反而关闭条件调制的 C 结构取得最佳带噪 F1。正则化能缩小训练—验证差距，但过强正则或过度压缩分类头会导致欠拟合。”")

    source = document.add_paragraph()
    source.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = source.add_run("数据来源：E:\\AAA\\p1\\checkpoints 下的 metrics.csv、train.log 与 test_predictions.csv。")
    set_font(run, 8.5, color="666666")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    make_document()

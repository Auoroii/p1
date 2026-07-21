$ErrorActionPreference = 'Stop'

$scriptDir = if ([string]::IsNullOrWhiteSpace($PSScriptRoot)) {
    Join-Path (Get-Location).Path 'reports'
} else {
    $PSScriptRoot
}
$outputDir = Join-Path $scriptDir '.'
$qaDir = Join-Path $scriptDir '_qa_kemocon_split'
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
New-Item -ItemType Directory -Force -Path $qaDir | Out-Null

$docxPath = Join-Path $outputDir 'K-EmoCon_数据集五折划分方案.docx'
$pdfPath = Join-Path $qaDir 'K-EmoCon_数据集五折划分方案.pdf'

function Get-WordColor([string]$hex) {
    $r = [Convert]::ToInt32($hex.Substring(0, 2), 16)
    $g = [Convert]::ToInt32($hex.Substring(2, 2), 16)
    $b = [Convert]::ToInt32($hex.Substring(4, 2), 16)
    return $r + (256 * $g) + (65536 * $b)
}

$blue = Get-WordColor '2E74B5'
$darkBlue = Get-WordColor '1F4D78'
$lightGray = Get-WordColor 'F2F4F7'
$midGray = Get-WordColor '667085'
$calloutBlue = Get-WordColor 'EAF2F8'
$white = Get-WordColor 'FFFFFF'

$word = $null
$doc = $null

function Set-FontEastAsia($range, [string]$name = 'Microsoft YaHei') {
    $range.Font.NameFarEast = $name
}

function Add-Paragraph {
    param(
        [string]$Text = '',
        [int]$Style = -1,
        [bool]$Bold = $false,
        [bool]$Italic = $false,
        [Nullable[int]]$Color = $null,
        [Nullable[float]]$Size = $null,
        [int]$Alignment = -1,
        [float]$SpaceBefore = -1,
        [float]$SpaceAfter = -1,
        [bool]$KeepWithNext = $false
    )
    $endRange = $script:doc.Content
    $endRange.Collapse(0)
    $p = $script:doc.Paragraphs.Add($endRange)
    $p.Range.Text = $Text
    $p.Range.Style = $script:doc.Styles.Item($Style)
    $p.Range.Font.Bold = [int]$Bold
    $p.Range.Font.Italic = [int]$Italic
    Set-FontEastAsia $p.Range
    if ($null -ne $Color) { $p.Range.Font.Color = $Color.Value }
    if ($null -ne $Size) { $p.Range.Font.Size = $Size.Value }
    if ($Alignment -ge 0) { $p.Alignment = $Alignment }
    if ($SpaceBefore -ge 0) { $p.SpaceBefore = $SpaceBefore }
    if ($SpaceAfter -ge 0) { $p.SpaceAfter = $SpaceAfter }
    $p.KeepWithNext = [int]$KeepWithNext
    $p.Range.InsertParagraphAfter()
    return $p
}

function Add-Bullet([string]$Text, [int]$Level = 1) {
    $p = Add-Paragraph -Text $Text -Style -1 -SpaceAfter 8
    $p.Range.ListFormat.ApplyBulletDefault()
    $p.LeftIndent = 36
    $p.FirstLineIndent = -18
    if ($Level -gt 1) { $p.LeftIndent = 54 }
    return $p
}

function Add-Numbered([string]$Text) {
    $p = Add-Paragraph -Text $Text -Style -1 -SpaceAfter 8
    $p.Range.ListFormat.ApplyNumberDefault()
    $p.LeftIndent = 36
    $p.FirstLineIndent = -18
    return $p
}

function Set-CellText($cell, [string]$Text, [bool]$Bold = $false, [Nullable[int]]$Color = $null, [float]$Size = 10) {
    $cell.Range.Text = $Text
    $cell.Range.Font.Name = 'Calibri'
    $cell.Range.Font.NameFarEast = 'Microsoft YaHei'
    $cell.Range.Font.Size = $Size
    $cell.Range.Font.Bold = [int]$Bold
    if ($null -ne $Color) { $cell.Range.Font.Color = $Color.Value }
    $cell.Range.ParagraphFormat.SpaceAfter = 0
    $cell.Range.ParagraphFormat.LineSpacingRule = 0
    $cell.VerticalAlignment = 1
}

function Add-Table {
    param(
        [string[]]$Headers,
        [object[][]]$Rows,
        [float[]]$Widths,
        [float]$FontSize = 10
    )
    $endRange = $script:doc.Content
    $endRange.Collapse(0)
    $table = $script:doc.Tables.Add($endRange, $Rows.Count + 1, $Headers.Count)
    $table.AllowAutoFit = 0
    $table.Borders.Enable = 1
    $table.Rows.Alignment = 0
    $table.Rows.LeftIndent = 6
    $table.TopPadding = 4
    $table.BottomPadding = 4
    $table.LeftPadding = 6
    $table.RightPadding = 6
    $table.Rows.Item(1).HeadingFormat = -1
    $table.Rows.Item(1).AllowBreakAcrossPages = 0
    for ($c = 1; $c -le $Headers.Count; $c++) {
        $table.Columns.Item($c).Width = $Widths[$c - 1]
        $cell = $table.Cell(1, $c)
        Set-CellText $cell $Headers[$c - 1] $true $darkBlue $FontSize
        $cell.Shading.BackgroundPatternColor = $lightGray
    }
    for ($r = 0; $r -lt $Rows.Count; $r++) {
        $table.Rows.Item($r + 2).AllowBreakAcrossPages = 0
        for ($c = 0; $c -lt $Headers.Count; $c++) {
            Set-CellText $table.Cell($r + 2, $c + 1) ([string]$Rows[$r][$c]) $false $null $FontSize
        }
    }
    $after = $table.Range
    $after.Collapse(0)
    $after.InsertParagraphAfter()
    return $table
}

function Add-PageBreak {
    $endRange = $script:doc.Content
    $endRange.Collapse(0)
    $endRange.InsertBreak(7)
}

try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Add()
    $script:doc = $doc

    # Page setup: standard_business_brief preset.
    $section = $doc.Sections.Item(1)
    $section.PageSetup.Orientation = 0
    $section.PageSetup.PaperSize = 2
    $section.PageSetup.TopMargin = 72
    $section.PageSetup.BottomMargin = 72
    $section.PageSetup.LeftMargin = 72
    $section.PageSetup.RightMargin = 72
    $section.PageSetup.HeaderDistance = 35.424
    $section.PageSetup.FooterDistance = 35.424

    # Style system.
    $normal = $doc.Styles.Item(-1)
    $normal.Font.Name = 'Calibri'
    $normal.Font.NameFarEast = 'Microsoft YaHei'
    $normal.Font.Size = 11
    $normal.Font.Color = Get-WordColor '101828'
    $normal.ParagraphFormat.Alignment = 3
    $normal.ParagraphFormat.SpaceAfter = 6
    $normal.ParagraphFormat.LineSpacingRule = 5
    $normal.ParagraphFormat.LineSpacing = 13.2

    $h1 = $doc.Styles.Item(-2)
    $h1.Font.Name = 'Calibri'
    $h1.Font.NameFarEast = 'Microsoft YaHei'
    $h1.Font.Size = 16
    $h1.Font.Bold = 1
    $h1.Font.Color = $blue
    $h1.ParagraphFormat.SpaceBefore = 16
    $h1.ParagraphFormat.SpaceAfter = 8
    $h1.ParagraphFormat.KeepWithNext = -1

    $h2 = $doc.Styles.Item(-3)
    $h2.Font.Name = 'Calibri'
    $h2.Font.NameFarEast = 'Microsoft YaHei'
    $h2.Font.Size = 13
    $h2.Font.Bold = 1
    $h2.Font.Color = $blue
    $h2.ParagraphFormat.SpaceBefore = 12
    $h2.ParagraphFormat.SpaceAfter = 6
    $h2.ParagraphFormat.KeepWithNext = -1

    $h3 = $doc.Styles.Item(-4)
    $h3.Font.Name = 'Calibri'
    $h3.Font.NameFarEast = 'Microsoft YaHei'
    $h3.Font.Size = 12
    $h3.Font.Bold = 1
    $h3.Font.Color = $darkBlue
    $h3.ParagraphFormat.SpaceBefore = 8
    $h3.ParagraphFormat.SpaceAfter = 4
    $h3.ParagraphFormat.KeepWithNext = -1

    # Quiet running header and page-number footer.
    $header = $section.Headers.Item(1).Range
    $header.Text = 'K-EmoCon 数据集划分方案  |  方法章节建议稿'
    $header.Font.Name = 'Calibri'
    $header.Font.NameFarEast = 'Microsoft YaHei'
    $header.Font.Size = 8.5
    $header.Font.Color = $midGray
    $header.ParagraphFormat.Alignment = 0

    $footer = $section.Footers.Item(1).Range
    $footer.Text = '第 '
    $footer.Font.NameFarEast = 'Microsoft YaHei'
    $footer.Font.Size = 8.5
    $footer.Font.Color = $midGray
    $footer.ParagraphFormat.Alignment = 2
    $footer.Collapse(0)
    $section.Footers.Item(1).Range.Fields.Add($footer, 33) | Out-Null
    $footer = $section.Footers.Item(1).Range
    $footer.Collapse(0)
    $footer.InsertAfter(' 页')

    # Memo masthead.
    Add-Paragraph -Text '研究方法备忘录' -Style -1 -Bold $true -Color $blue -Size 10 -SpaceAfter 6 | Out-Null
    Add-Paragraph -Text 'K-EmoCon 数据集划分方案' -Style -1 -Bold $true -Color $darkBlue -Size 24 -SpaceAfter 4 | Out-Null
    Add-Paragraph -Text '五折、说话人与会话独立的双人组交叉验证' -Style -1 -Color $midGray -Size 13 -SpaceAfter 14 | Out-Null
    Add-Table -Headers @('项目', '内容') -Rows @(
        @('适用任务', 'K-EmoCon 四象限语音情绪识别'),
        @('数据版本', '当前项目 data/kemocon/manifests/all.csv'),
        @('样本规模', '1,861 个语音片段；32 名参与者；16 场双人辩论'),
        @('建议协议', '5-fold dyad-grouped cross-validation（固定映射，5 次轮转）'),
        @('版本日期', '2026 年 7 月 20 日')
    ) -Widths @(105, 363) -FontSize 10 | Out-Null

    Add-Paragraph -Text '结论先行' -Style -2 | Out-Null
    $callout = Add-Paragraph -Text '最推荐的形式：以整场双人辩论（debate_id）为最小分组单位做五折交叉验证。一次辩论中的两名说话人及其全部片段必须进入同一个折；每轮用 3 折训练、1 折验证、1 折测试，循环 5 次，使每个折恰好测试一次。该方案同时实现说话人独立和会话独立，并避免同一对话双方跨集合造成的关系泄漏。' -Style -1 -Bold $true -Color $darkBlue -SpaceAfter 10
    $callout.Range.Shading.BackgroundPatternColor = $calloutBlue
    $callout.Range.ParagraphFormat.LeftIndent = 8
    $callout.Range.ParagraphFormat.RightIndent = 8
    $callout.Range.ParagraphFormat.SpaceBefore = 6
    $callout.Range.ParagraphFormat.SpaceAfter = 8

    Add-Paragraph -Text '1. 为什么这样划分' -Style -2 | Out-Null
    Add-Bullet '随机按片段划分不可取：同一说话人的音色、语速、录音条件和同一辩论的背景噪声会同时出现在训练集与测试集，模型可能记住身份或环境，而非真正学习情绪。' | Out-Null
    Add-Bullet '仅按说话人分组仍不够稳妥：如果把一场辩论的两名参与者拆开，训练集可能包含测试说话人的对话伙伴；双方共享话题、时序、环境和互动线索，仍可能产生关系泄漏。' | Out-Null
    Add-Bullet '按 debate_id 整组划分可同时隔离人物与会话：每个参与者只属于一场辩论，因此整场分组天然满足 speaker-independent，并进一步满足 session/dyad-independent。' | Out-Null

    Add-Paragraph -Text '2. 划分单位与硬性约束' -Style -2 | Out-Null
    Add-Numbered '分组键使用 debate_id，而不是 sample_id、音频片段或单个 participant_id。' | Out-Null
    Add-Numbered '同一 debate_id 的两名参与者、所有时间片、所有标签记录必须进入同一折。' | Out-Null
    Add-Numbered '任何预处理统计量（归一化均值/方差、特征选择、采样权重等）只能由当前轮训练折计算。' | Out-Null
    Add-Numbered '数据增强只用于训练折；验证折仅用于早停和模型选择；测试折不得参与阈值选择或超参数调整。' | Out-Null
    Add-Numbered '折映射一旦确定，应保存为版本化清单，并在所有模型、消融实验和随机种子中复用。' | Out-Null

    Add-PageBreak

    Add-Paragraph -Text '3. 建议固定五折映射' -Style -2 | Out-Null
    Add-Paragraph -Text '下表基于当前 all.csv 的 16 个 debate_id、1,861 个片段和四类标签计数生成。目标是在不拆分任何辩论对的前提下，使每折均包含四类样本，并尽量平衡类别比例。因为 16 个辩论无法被 5 整除，A 折包含 4 场，其余各含 3 场；因此最终总结果应同时报告“逐折均值±标准差”和合并的 OOF 指标。若 manifest 发生变化，需要重新生成并重新审计该映射。' -Style -1 | Out-Null

    Add-Paragraph -Text '3.1 折与辩论对' -Style -3 | Out-Null
    Add-Table -Headers @('折', '包含的 debate_id', '参与者数', '样本数') -Rows @(
        @('A', 'p1.p2；p23.p24；p27.p28；p5.p6', '8', '500'),
        @('B', 'p13.p14；p25.p26；p9.p10', '6', '328'),
        @('C', 'p15.p16；p17.p18；p29.p30', '6', '331'),
        @('D', 'p11.p12；p3.p4；p7.p8', '6', '364'),
        @('E', 'p19.p20；p21.p22；p31.p32', '6', '338')
    ) -Widths @(42, 276, 70, 80) -FontSize 9.5 | Out-Null

    Add-Paragraph -Text '3.2 各折标签分布（计数及折内占比）' -Style -3 | Out-Null
    Add-Table -Headers @('折', 'N', 'LALV', 'LAHV', 'HALV', 'HAHV') -Rows @(
        @('A', '500', '36（7.2%）', '134（26.8%）', '88（17.6%）', '242（48.4%）'),
        @('B', '328', '41（12.5%）', '64（19.5%）', '82（25.0%）', '141（43.0%）'),
        @('C', '331', '34（10.3%）', '115（34.7%）', '36（10.9%）', '146（44.1%）'),
        @('D', '364', '40（11.0%）', '149（40.9%）', '45（12.4%）', '130（35.7%）'),
        @('E', '338', '27（8.0%）', '119（35.2%）', '49（14.5%）', '143（42.3%）'),
        @('合计', '1,861', '178（9.6%）', '581（31.2%）', '300（16.1%）', '802（43.1%）')
    ) -Widths @(42, 54, 93, 93, 93, 93) -FontSize 9.2 | Out-Null
    Add-Paragraph -Text '类别记号：LALV=低唤醒低效价，LAHV=低唤醒高效价，HALV=高唤醒低效价，HAHV=高唤醒高效价。该数据本身类别不均衡，折间完全等比例在组约束下不可实现，因此训练阶段仍需使用仅由训练折计算的类别权重，并重点报告 Macro-F1 与 UAR。' -Style -1 -Italic $true -Color $midGray -Size 9.5 | Out-Null

    Add-Paragraph -Text '4. 五次 train / validation / test 轮转' -Style -2 | Out-Null
    Add-Paragraph -Text '五折交叉验证不是把数据固定切成 80%/20% 后只训练一次，而是让每个折轮流充当测试集。为避免额外从训练折中随机抽验证数据，建议采用固定的循环相邻验证折：测试折的下一个折用于验证，其余三折用于训练。' -Style -1 | Out-Null
    Add-Table -Headers @('运行', '训练折', '验证折', '测试折') -Rows @(
        @('Run 1', 'C + D + E', 'B', 'A'),
        @('Run 2', 'D + E + A', 'C', 'B'),
        @('Run 3', 'E + A + B', 'D', 'C'),
        @('Run 4', 'A + B + C', 'E', 'D'),
        @('Run 5', 'B + C + D', 'A', 'E')
    ) -Widths @(60, 210, 99, 99) -FontSize 10 | Out-Null
    Add-Paragraph -Text '解释：以 Run 1 为例，A 折的 8 名说话人及 4 场辩论在整个训练和验证阶段完全不可见；B 折只负责早停和选择最佳 checkpoint；C、D、E 折用于参数学习。完成后只在 A 折评估一次。其余运行按同样规则轮换。' -Style -1 | Out-Null

    Add-PageBreak

    Add-Paragraph -Text '5. 每一轮的标准训练流程' -Style -2 | Out-Null
    Add-Numbered '根据固定映射读取当前轮的 train、validation、test debate_id，并断言三者的 participant_id 与 debate_id 交集均为空。' | Out-Null
    Add-Numbered '只在训练折上拟合归一化、特征变换、类别权重和采样策略；验证与测试仅使用训练折生成的参数。' | Out-Null
    Add-Numbered '训练期间只观察训练损失和验证指标。推荐以 validation Macro-F1 或 UAR 早停，并保存该指标最优的 checkpoint。' | Out-Null
    Add-Numbered '加载最佳 checkpoint 后，在测试折上执行一次最终推理；保存逐样本预测、真实标签、participant_id、debate_id 和随机种子。' | Out-Null
    Add-Numbered '完成 5 轮后，拼接五个测试折的预测形成 OOF（out-of-fold）结果，使 1,861 个样本各被测试恰好一次。' | Out-Null

    Add-Paragraph -Text '6. 标签定义建议' -Style -2 | Out-Null
    Add-Paragraph -Text '主实验建议使用参与者自评标签，因为它与个体主观情绪最直接；外部观察者平均标签可作为单独的稳健性实验，不应在同一次划分或同一目标中混合。若当前任务采用 1–5 量表并将中性值 3 划入高侧，可明确写为：' -Style -1 | Out-Null
    Add-Table -Headers @('维度', '低', '高') -Rows @(
        @('Arousal', '值 < 3', '值 ≥ 3'),
        @('Valence', '值 < 3', '值 ≥ 3')
    ) -Widths @(130, 169, 169) -FontSize 10 | Out-Null
    Add-Paragraph -Text '四象限类别由两个二值维度组合得到。阈值定义必须在所有折、所有模型中保持一致；如果比较 self 与 mean_three，应分别生成实验结果并清楚标注，不要把两类标签源混在一个训练集里。' -Style -1 | Out-Null

    Add-Paragraph -Text '7. 指标与汇报方式' -Style -2 | Out-Null
    Add-Bullet '每折至少报告 Accuracy、Macro-F1、UAR（四类 recall 的宏平均）和混淆矩阵。' | Out-Null
    Add-Bullet '主表报告 5 折指标的均值 ± 标准差；它体现模型跨未见说话人与未见会话的稳定性。' | Out-Null
    Add-Bullet '另报告合并 OOF 预测得到的整体 Accuracy、Macro-F1、UAR 和单个全局混淆矩阵；OOF 指标按样本数自然加权。' | Out-Null
    Add-Bullet '补充逐说话人指标与箱线图，防止总体分数被片段数较多或更容易的说话人主导。' | Out-Null
    Add-Bullet '存在明显类别不均衡时，不以 Accuracy 作为唯一主指标；建议将 Macro-F1 设为主指标，UAR 为并列关键指标。' | Out-Null

    Add-Paragraph -Text '8. 随机种子与实验预算' -Style -2 | Out-Null
    Add-Paragraph -Text '开发阶段可先用 1 个随机种子完成 5 折，确认数据管线无泄漏。最终结果建议使用 3 个种子（例如 42、3407、2026），总计 5 折 × 3 种子 = 15 次训练。应在同一折映射下汇总种子波动，不能为不同模型重新搜索更有利的折分配。' -Style -1 | Out-Null

    Add-PageBreak

    Add-Paragraph -Text '9. 与当前项目实现的衔接' -Style -2 | Out-Null
    Add-Paragraph -Text '当前项目已经具备 group_kfold 思路，但正式实验还需要把“分组键、五折映射和轮转规则”固定下来，并对每折类别分布做审计。普通 KFold 只保证组不交叉，不保证四类分布平衡；因此建议直接读取本文件给出的固定映射，或实现带组约束的分层搜索后保存同等格式的映射。' -Style -1 | Out-Null
    Add-Paragraph -Text '配置示意' -Style -3 | Out-Null
    $code = Add-Paragraph -Text "split:`n  method: fixed_dyad_group_5fold`n  group_key: debate_id`n  n_splits: 5`n  test_fold: A`n  val_fold: B`n  seed: 42" -Style -1 -Color $darkBlue -Size 9.5 -SpaceAfter 10
    $code.Range.Font.Name = 'Consolas'
    $code.Range.Font.NameFarEast = 'Microsoft YaHei'
    $code.Range.Shading.BackgroundPatternColor = $lightGray
    $code.Range.ParagraphFormat.LeftIndent = 12
    $code.Range.ParagraphFormat.RightIndent = 12
    $code.Range.ParagraphFormat.SpaceBefore = 6
    $code.Range.ParagraphFormat.SpaceAfter = 8
    Add-Paragraph -Text '执行 Run 2–Run 5 时，只更新 test_fold 与 val_fold；fold→debate_id 的映射保持不变。建议同时导出 split_manifest.csv，至少包含 sample_id、participant_id、debate_id、label、fold 五列，便于审计和复现实验。' -Style -1 | Out-Null

    Add-Paragraph -Text '10. 数据泄漏验收清单' -Style -2 | Out-Null
    Add-Table -Headers @('检查项', '通过条件') -Rows @(
        @('说话人隔离', 'train、validation、test 的 participant_id 两两无交集'),
        @('会话隔离', 'train、validation、test 的 debate_id 两两无交集'),
        @('片段唯一性', 'sample_id 在三个集合中只出现一次'),
        @('标签覆盖', '每个验证折和测试折均包含四类标签'),
        @('训练统计', '归一化、类别权重、采样概率仅由训练折计算'),
        @('增强范围', '数据增强只作用于训练折'),
        @('模型选择', '只依据验证折选择 checkpoint 和超参数'),
        @('最终测试', '测试折不参与早停，最佳模型只评估一次'),
        @('复现材料', '保存固定折映射、配置、种子、逐样本 OOF 预测')
    ) -Widths @(135, 333) -FontSize 9.5 | Out-Null

    Add-Paragraph -Text '11. 可直接写入论文的方法描述' -Style -2 | Out-Null
    $paperText = '为避免说话人身份、录音条件与对话上下文在训练集和测试集之间泄漏，本研究采用五折双人组交叉验证。我们以 K-EmoCon 的 debate_id 为分组单位，将同一场辩论中的两名参与者及其全部语音片段分配到同一折，因此训练、验证与测试集合在说话人和会话层面均相互独立。每次实验使用三折训练、一折验证和一折测试，并循环五次，使每一折恰好作为测试集一次。所有归一化参数、类别权重及采样策略均仅由当前训练折估计；验证折用于早停与模型选择，测试折仅用于最终评估。我们报告五折 Accuracy、Macro-F1 与 UAR 的均值和标准差，并基于所有折的 out-of-fold 预测计算整体指标与混淆矩阵。'
    $quote = Add-Paragraph -Text $paperText -Style -1 -Italic $true -Color $darkBlue -SpaceAfter 10
    $quote.Range.Shading.BackgroundPatternColor = $calloutBlue
    $quote.Range.ParagraphFormat.LeftIndent = 12
    $quote.Range.ParagraphFormat.RightIndent = 12

    Add-Paragraph -Text '12. 参考依据' -Style -2 | Out-Null
    Add-Paragraph -Text 'Park, C. Y. et al. K-EmoCon, a multimodal sensor dataset for continuous emotion recognition in naturalistic conversations. Scientific Data, 2020.（原始数据集与双人辩论结构）' -Style -1 -Size 9.5 | Out-Null
    Add-Paragraph -Text 'CochCeps-Augment, 2024.（在 K-EmoCon 上采用 speaker-independent five-fold cross-validation，保持整名说话人只属于一个折）' -Style -1 -Size 9.5 | Out-Null
    Add-Paragraph -Text 'SGMT, 2026.（采用 participant-pair GroupKFold，强调仅做 leave-one-speaker-out 可能仍保留其对话伙伴而引入泄漏）' -Style -1 -Size 9.5 | Out-Null

    # Add document properties and fields.
    $doc.BuiltInDocumentProperties.Item('Title').Value = 'K-EmoCon 数据集五折划分方案'
    $doc.BuiltInDocumentProperties.Item('Subject').Value = '说话人与会话独立的双人组五折交叉验证'
    $doc.BuiltInDocumentProperties.Item('Author').Value = '项目方法建议稿'

    $doc.Repaginate()
    $doc.SaveAs2($docxPath, 16)
    $doc.ExportAsFixedFormat($pdfPath, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1, $true, $true, $false)
    $pageCount = $doc.ComputeStatistics(2)
    $tableCount = $doc.Tables.Count
    $paragraphCount = $doc.Paragraphs.Count

    $doc.Close($false)
    $word.Quit()
    $doc = $null
    $word = $null
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()

    Write-Output "DOCX=$docxPath"
    Write-Output "PDF=$pdfPath"
    Write-Output "PAGES=$pageCount"
    Write-Output "TABLES=$tableCount"
    Write-Output "PARAGRAPHS=$paragraphCount"
}
catch {
    if ($null -ne $doc) { try { $doc.Close($false) } catch {} }
    if ($null -ne $word) { try { $word.Quit() } catch {} }
    throw
}

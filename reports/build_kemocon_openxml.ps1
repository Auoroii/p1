$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$workspace = (Get-Location).Path
$reportDir = Join-Path $workspace 'reports'
$templatePath = Join-Path $reportDir 'K_EmoCon_实验总结与结果解读.docx'
$outputPath = Join-Path $reportDir 'K-EmoCon_数据集五折划分方案.docx'

function Xml-Escape([string]$value) {
    if ($null -eq $value) { return '' }
    return [System.Security.SecurityElement]::Escape($value)
}

function Run-Xml {
    param(
        [string]$Text,
        [int]$Size = 22,
        [string]$Color = '101828',
        [bool]$Bold = $false,
        [bool]$Italic = $false,
        [string]$AsciiFont = 'Calibri',
        [string]$EastAsiaFont = 'Microsoft YaHei'
    )
    $b = if ($Bold) { '<w:b/><w:bCs/>' } else { '' }
    $i = if ($Italic) { '<w:i/><w:iCs/>' } else { '' }
    $parts = $Text -split "`n", -1
    $runs = New-Object System.Collections.Generic.List[string]
    for ($index = 0; $index -lt $parts.Count; $index++) {
        $escaped = Xml-Escape $parts[$index]
        $runs.Add("<w:r><w:rPr><w:rFonts w:ascii=`"$AsciiFont`" w:hAnsi=`"$AsciiFont`" w:eastAsia=`"$EastAsiaFont`"/>$b$i<w:color w:val=`"$Color`"/><w:sz w:val=`"$Size`"/><w:szCs w:val=`"$Size`"/></w:rPr><w:t xml:space=`"preserve`">$escaped</w:t></w:r>")
        if ($index -lt ($parts.Count - 1)) { $runs.Add('<w:r><w:br/></w:r>') }
    }
    return ($runs -join '')
}

function Paragraph-Xml {
    param(
        [string]$Text,
        [ValidateSet('body','masthead','title','subtitle','h1','h2','h3','bullet','number','callout','note','code','right')]
        [string]$Kind = 'body',
        [string]$NumberPrefix = ''
    )
    $pPr = '<w:widowControl/><w:spacing w:after="120" w:line="264" w:lineRule="auto"/><w:jc w:val="both"/>'
    $size = 22
    $color = '101828'
    $bold = $false
    $italic = $false
    $ascii = 'Calibri'
    $displayText = $Text
    switch ($Kind) {
        'masthead' {
            $pPr = '<w:keepNext/><w:spacing w:after="120"/><w:jc w:val="left"/>'
            $size = 20; $color = '2E74B5'; $bold = $true
        }
        'title' {
            $pPr = '<w:keepNext/><w:spacing w:after="80"/><w:jc w:val="left"/>'
            $size = 48; $color = '1F4D78'; $bold = $true
        }
        'subtitle' {
            $pPr = '<w:keepNext/><w:spacing w:after="280"/><w:jc w:val="left"/>'
            $size = 26; $color = '667085'
        }
        'h1' {
            $pPr = '<w:pStyle w:val="Heading1"/><w:keepNext/><w:keepLines/><w:spacing w:before="320" w:after="160"/><w:jc w:val="left"/>'
            $size = 32; $color = '2E74B5'; $bold = $true
        }
        'h2' {
            $pPr = '<w:pStyle w:val="Heading2"/><w:keepNext/><w:keepLines/><w:spacing w:before="240" w:after="120"/><w:jc w:val="left"/>'
            $size = 26; $color = '2E74B5'; $bold = $true
        }
        'h3' {
            $pPr = '<w:pStyle w:val="Heading3"/><w:keepNext/><w:keepLines/><w:spacing w:before="160" w:after="80"/><w:jc w:val="left"/>'
            $size = 24; $color = '1F4D78'; $bold = $true
        }
        'bullet' {
            $pPr = '<w:widowControl/><w:ind w:left="720" w:hanging="360"/><w:spacing w:after="160" w:line="280" w:lineRule="auto"/><w:jc w:val="both"/>'
            $displayText = "•  $Text"
        }
        'number' {
            $pPr = '<w:widowControl/><w:ind w:left="720" w:hanging="360"/><w:spacing w:after="160" w:line="280" w:lineRule="auto"/><w:jc w:val="both"/>'
            $displayText = "$NumberPrefix  $Text"
        }
        'callout' {
            $pPr = '<w:keepLines/><w:pBdr><w:left w:val="single" w:sz="18" w:space="10" w:color="2E74B5"/></w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="EAF2F8"/><w:ind w:left="200" w:right="200"/><w:spacing w:before="120" w:after="180" w:line="276" w:lineRule="auto"/><w:jc w:val="both"/>'
            $size = 22; $color = '1F4D78'; $bold = $true
        }
        'note' {
            $pPr = '<w:keepLines/><w:spacing w:after="120" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/>'
            $size = 19; $color = '667085'; $italic = $true
        }
        'code' {
            $pPr = '<w:keepLines/><w:shd w:val="clear" w:color="auto" w:fill="F2F4F7"/><w:ind w:left="240" w:right="240"/><w:spacing w:before="120" w:after="160" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/>'
            $size = 19; $color = '1F4D78'; $ascii = 'Consolas'
        }
        'right' {
            $pPr = '<w:spacing w:after="80"/><w:jc w:val="right"/>'
            $size = 18; $color = '667085'
        }
    }
    $run = Run-Xml -Text $displayText -Size $size -Color $color -Bold $bold -Italic $italic -AsciiFont $ascii
    return "<w:p><w:pPr>$pPr</w:pPr>$run</w:p>"
}

function PageBreak-Xml {
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
}

function Table-Xml {
    param(
        [string[]]$Headers,
        [object[][]]$Rows,
        [int[]]$Widths,
        [int]$FontSize = 20,
        [int[]]$CenterColumns = @()
    )
    $grid = ($Widths | ForEach-Object { "<w:gridCol w:w=`"$_`"/>" }) -join ''
    $xml = New-Object System.Collections.Generic.List[string]
    $xml.Add('<w:tbl>')
    $xml.Add('<w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="9360" w:type="dxa"/><w:tblInd w:w="120" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="80" w:type="dxa"/><w:start w:w="120" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/><w:end w:w="120" w:type="dxa"/></w:tblCellMar><w:tblBorders><w:top w:val="single" w:sz="4" w:color="BFC7D5"/><w:left w:val="single" w:sz="4" w:color="BFC7D5"/><w:bottom w:val="single" w:sz="4" w:color="BFC7D5"/><w:right w:val="single" w:sz="4" w:color="BFC7D5"/><w:insideH w:val="single" w:sz="4" w:color="D0D5DD"/><w:insideV w:val="single" w:sz="4" w:color="D0D5DD"/></w:tblBorders></w:tblPr>')
    $xml.Add("<w:tblGrid>$grid</w:tblGrid>")

    $xml.Add('<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>')
    for ($c = 0; $c -lt $Headers.Count; $c++) {
        $align = if ($CenterColumns -contains $c) { 'center' } else { 'left' }
        $headerRun = Run-Xml -Text $Headers[$c] -Size $FontSize -Color '1F4D78' -Bold $true
        $xml.Add("<w:tc><w:tcPr><w:tcW w:w=`"$($Widths[$c])`" w:type=`"dxa`"/><w:shd w:val=`"clear`" w:color=`"auto`" w:fill=`"F2F4F7`"/><w:vAlign w:val=`"center`"/></w:tcPr><w:p><w:pPr><w:keepLines/><w:spacing w:after=`"0`"/><w:jc w:val=`"$align`"/></w:pPr>$headerRun</w:p></w:tc>")
    }
    $xml.Add('</w:tr>')

    for ($r = 0; $r -lt $Rows.Count; $r++) {
        $fill = if (($r % 2) -eq 1) { 'FAFBFC' } else { 'FFFFFF' }
        $xml.Add('<w:tr><w:trPr><w:cantSplit/></w:trPr>')
        for ($c = 0; $c -lt $Headers.Count; $c++) {
            $align = if ($CenterColumns -contains $c) { 'center' } else { 'left' }
            $bodyRun = Run-Xml -Text ([string]$Rows[$r][$c]) -Size $FontSize -Color '101828'
            $xml.Add("<w:tc><w:tcPr><w:tcW w:w=`"$($Widths[$c])`" w:type=`"dxa`"/><w:shd w:val=`"clear`" w:color=`"auto`" w:fill=`"$fill`"/><w:vAlign w:val=`"center`"/></w:tcPr><w:p><w:pPr><w:keepLines/><w:spacing w:after=`"0`" w:line=`"220`" w:lineRule=`"auto`"/><w:jc w:val=`"$align`"/></w:pPr>$bodyRun</w:p></w:tc>")
        }
        $xml.Add('</w:tr>')
    }
    $xml.Add('</w:tbl>')
    $xml.Add('<w:p><w:pPr><w:spacing w:after="80"/></w:pPr></w:p>')
    return ($xml -join '')
}

function Replace-ZipEntry($zip, [string]$entryName, [string]$content) {
    $old = $zip.GetEntry($entryName)
    if ($null -ne $old) { $old.Delete() }
    $entry = $zip.CreateEntry($entryName, [System.IO.Compression.CompressionLevel]::Optimal)
    $stream = $entry.Open()
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $writer = New-Object System.IO.StreamWriter($stream, $utf8)
    $writer.Write($content)
    $writer.Flush()
    $writer.Dispose()
}

$body = New-Object System.Collections.Generic.List[string]

$body.Add((Paragraph-Xml '研究方法备忘录' 'masthead'))
$body.Add((Paragraph-Xml 'K-EmoCon 数据集划分方案' 'title'))
$body.Add((Paragraph-Xml '五折、说话人与会话独立的双人组交叉验证' 'subtitle'))
$body.Add((Table-Xml @('项目','内容') @(
    @('适用任务','K-EmoCon 四象限语音情绪识别'),
    @('数据版本','当前项目 data/kemocon/manifests/all.csv'),
    @('样本规模','1,861 个语音片段；32 名参与者；16 场双人辩论'),
    @('建议协议','5-fold dyad-grouped cross-validation（固定映射，5 次轮转）'),
    @('版本日期','2026 年 7 月 20 日')
) @(2100,7260) 20 @()))

$body.Add((Paragraph-Xml '结论先行' 'h1'))
$body.Add((Paragraph-Xml '最推荐的形式：以整场双人辩论（debate_id）为最小分组单位做五折交叉验证。一次辩论中的两名说话人及其全部片段必须进入同一个折；每轮用 3 折训练、1 折验证、1 折测试，循环 5 次，使每个折恰好测试一次。该方案同时实现说话人独立和会话独立，并避免同一对话双方跨集合造成的关系泄漏。' 'callout'))

$body.Add((Paragraph-Xml '1. 为什么这样划分' 'h1'))
$body.Add((Paragraph-Xml '随机按片段划分不可取：同一说话人的音色、语速、录音条件和同一辩论的背景噪声会同时出现在训练集与测试集，模型可能记住身份或环境，而非真正学习情绪。' 'bullet'))
$body.Add((Paragraph-Xml '仅按说话人分组仍不够稳妥：如果把一场辩论的两名参与者拆开，训练集可能包含测试说话人的对话伙伴；双方共享话题、时序、环境和互动线索，仍可能产生关系泄漏。' 'bullet'))
$body.Add((Paragraph-Xml '按 debate_id 整组划分可同时隔离人物与会话：每个参与者只属于一场辩论，因此整场分组天然满足 speaker-independent，并进一步满足 session/dyad-independent。' 'bullet'))

$body.Add((Paragraph-Xml '2. 划分单位与硬性约束' 'h1'))
$constraints = @(
    '分组键使用 debate_id，而不是 sample_id、音频片段或单个 participant_id。',
    '同一 debate_id 的两名参与者、所有时间片、所有标签记录必须进入同一折。',
    '任何预处理统计量（归一化均值/方差、特征选择、采样权重等）只能由当前轮训练折计算。',
    '数据增强只用于训练折；验证折仅用于早停和模型选择；测试折不得参与阈值选择或超参数调整。',
    '折映射一旦确定，应保存为版本化清单，并在所有模型、消融实验和随机种子中复用。'
)
for ($i = 0; $i -lt $constraints.Count; $i++) { $body.Add((Paragraph-Xml $constraints[$i] 'number' "$($i + 1).")) }

$body.Add((PageBreak-Xml))
$body.Add((Paragraph-Xml '3. 建议固定五折映射' 'h1'))
$body.Add((Paragraph-Xml '下表基于当前 all.csv 的 16 个 debate_id、1,861 个片段和四类标签计数生成。目标是在不拆分任何辩论对的前提下，使每折均包含四类样本，并尽量平衡类别比例。因为 16 个辩论无法被 5 整除，A 折包含 4 场，其余各含 3 场；因此最终总结果应同时报告“逐折均值±标准差”和合并的 OOF 指标。若 manifest 发生变化，需要重新生成并重新审计该映射。' 'body'))
$body.Add((Paragraph-Xml '3.1 折与辩论对' 'h2'))
$body.Add((Table-Xml @('折','包含的 debate_id','参与者数','样本数') @(
    @('A','p1.p2；p23.p24；p27.p28；p5.p6','8','500'),
    @('B','p13.p14；p25.p26；p9.p10','6','328'),
    @('C','p15.p16；p17.p18；p29.p30','6','331'),
    @('D','p11.p12；p3.p4；p7.p8','6','364'),
    @('E','p19.p20；p21.p22；p31.p32','6','338')
) @(840,5520,1400,1600) 19 @(0,2,3)))

$body.Add((Paragraph-Xml '3.2 各折标签分布（计数及折内占比）' 'h2'))
$body.Add((Table-Xml @('折','N','LALV','LAHV','HALV','HAHV') @(
    @('A','500','36（7.2%）','134（26.8%）','88（17.6%）','242（48.4%）'),
    @('B','328','41（12.5%）','64（19.5%）','82（25.0%）','141（43.0%）'),
    @('C','331','34（10.3%）','115（34.7%）','36（10.9%）','146（44.1%）'),
    @('D','364','40（11.0%）','149（40.9%）','45（12.4%）','130（35.7%）'),
    @('E','338','27（8.0%）','119（35.2%）','49（14.5%）','143（42.3%）'),
    @('合计','1,861','178（9.6%）','581（31.2%）','300（16.1%）','802（43.1%）')
) @(840,1080,1860,1860,1860,1860) 18 @(0,1,2,3,4,5)))
$body.Add((Paragraph-Xml '类别记号：LALV=低唤醒低效价，LAHV=低唤醒高效价，HALV=高唤醒低效价，HAHV=高唤醒高效价。该数据本身类别不均衡，折间完全等比例在组约束下不可实现，因此训练阶段仍需使用仅由训练折计算的类别权重，并重点报告 Macro-F1 与 UAR。' 'note'))

$body.Add((Paragraph-Xml '4. 五次 train / validation / test 轮转' 'h1'))
$body.Add((Paragraph-Xml '五折交叉验证不是把数据固定切成 80%/20% 后只训练一次，而是让每个折轮流充当测试集。为避免额外从训练折中随机抽验证数据，建议采用固定的循环相邻验证折：测试折的下一个折用于验证，其余三折用于训练。' 'body'))
$body.Add((Table-Xml @('运行','训练折','验证折','测试折') @(
    @('Run 1','C + D + E','B','A'),
    @('Run 2','D + E + A','C','B'),
    @('Run 3','E + A + B','D','C'),
    @('Run 4','A + B + C','E','D'),
    @('Run 5','B + C + D','A','E')
) @(1200,4200,1980,1980) 20 @(0,1,2,3)))
$body.Add((Paragraph-Xml '解释：以 Run 1 为例，A 折的 8 名说话人及 4 场辩论在整个训练和验证阶段完全不可见；B 折只负责早停和选择最佳 checkpoint；C、D、E 折用于参数学习。完成后只在 A 折评估一次。其余运行按同样规则轮换。' 'note'))

$body.Add((PageBreak-Xml))
$body.Add((Paragraph-Xml '5. 每一轮的标准训练流程' 'h1'))
$flow = @(
    '根据固定映射读取当前轮的 train、validation、test debate_id，并断言三者的 participant_id 与 debate_id 交集均为空。',
    '只在训练折上拟合归一化、特征变换、类别权重和采样策略；验证与测试仅使用训练折生成的参数。',
    '训练期间只观察训练损失和验证指标。推荐以 validation Macro-F1 或 UAR 早停，并保存该指标最优的 checkpoint。',
    '加载最佳 checkpoint 后，在测试折上执行一次最终推理；保存逐样本预测、真实标签、participant_id、debate_id 和随机种子。',
    '完成 5 轮后，拼接五个测试折的预测形成 OOF（out-of-fold）结果，使 1,861 个样本各被测试恰好一次。'
)
for ($i = 0; $i -lt $flow.Count; $i++) { $body.Add((Paragraph-Xml $flow[$i] 'number' "$($i + 1).")) }

$body.Add((Paragraph-Xml '6. 标签定义建议' 'h1'))
$body.Add((Paragraph-Xml '主实验建议使用参与者自评标签，因为它与个体主观情绪最直接；外部观察者平均标签可作为单独的稳健性实验，不应在同一次划分或同一目标中混合。若当前任务采用 1–5 量表并将中性值 3 划入高侧，可明确写为：' 'body'))
$body.Add((Table-Xml @('维度','低','高') @(
    @('Arousal','值 < 3','值 ≥ 3'),
    @('Valence','值 < 3','值 ≥ 3')
) @(2600,3380,3380) 20 @(0,1,2)))
$body.Add((Paragraph-Xml '四象限类别由两个二值维度组合得到。阈值定义必须在所有折、所有模型中保持一致；如果比较 self 与 mean_three，应分别生成实验结果并清楚标注，不要把两类标签源混在一个训练集里。' 'body'))

$body.Add((Paragraph-Xml '7. 指标与汇报方式' 'h1'))
$metrics = @(
    '每折至少报告 Accuracy、Macro-F1、UAR（四类 recall 的宏平均）和混淆矩阵。',
    '主表报告 5 折指标的均值 ± 标准差；它体现模型跨未见说话人与未见会话的稳定性。',
    '另报告合并 OOF 预测得到的整体 Accuracy、Macro-F1、UAR 和单个全局混淆矩阵；OOF 指标按样本数自然加权。',
    '补充逐说话人指标与箱线图，防止总体分数被片段数较多或更容易的说话人主导。',
    '存在明显类别不均衡时，不以 Accuracy 作为唯一主指标；建议将 Macro-F1 设为主指标，UAR 为并列关键指标。'
)
foreach ($item in $metrics) { $body.Add((Paragraph-Xml $item 'bullet')) }

$body.Add((Paragraph-Xml '8. 随机种子与实验预算' 'h1'))
$body.Add((Paragraph-Xml '开发阶段可先用 1 个随机种子完成 5 折，确认数据管线无泄漏。最终结果建议使用 3 个种子（例如 42、3407、2026），总计 5 折 × 3 种子 = 15 次训练。应在同一折映射下汇总种子波动，不能为不同模型重新搜索更有利的折分配。' 'body'))

$body.Add((PageBreak-Xml))
$body.Add((Paragraph-Xml '9. 与当前项目实现的衔接' 'h1'))
$body.Add((Paragraph-Xml '当前项目已经具备 group_kfold 思路，但正式实验还需要把“分组键、五折映射和轮转规则”固定下来，并对每折类别分布做审计。普通 KFold 只保证组不交叉，不保证四类分布平衡；因此建议直接读取本文件给出的固定映射，或实现带组约束的分层搜索后保存同等格式的映射。' 'body'))
$body.Add((Paragraph-Xml '配置示意' 'h2'))
$body.Add((Paragraph-Xml "split:`n  method: fixed_dyad_group_5fold`n  group_key: debate_id`n  n_splits: 5`n  test_fold: A`n  val_fold: B`n  seed: 42" 'code'))
$body.Add((Paragraph-Xml '执行 Run 2–Run 5 时，只更新 test_fold 与 val_fold；fold→debate_id 的映射保持不变。建议同时导出 split_manifest.csv，至少包含 sample_id、participant_id、debate_id、label、fold 五列，便于审计和复现实验。' 'body'))

$body.Add((Paragraph-Xml '10. 数据泄漏验收清单' 'h1'))
$body.Add((Table-Xml @('检查项','通过条件') @(
    @('说话人隔离','train、validation、test 的 participant_id 两两无交集'),
    @('会话隔离','train、validation、test 的 debate_id 两两无交集'),
    @('片段唯一性','sample_id 在三个集合中只出现一次'),
    @('标签覆盖','每个验证折和测试折均包含四类标签'),
    @('训练统计','归一化、类别权重、采样概率仅由训练折计算'),
    @('增强范围','数据增强只作用于训练折'),
    @('模型选择','只依据验证折选择 checkpoint 和超参数'),
    @('最终测试','测试折不参与早停，最佳模型只评估一次'),
    @('复现材料','保存固定折映射、配置、种子、逐样本 OOF 预测')
) @(2700,6660) 19 @()))

$body.Add((PageBreak-Xml))
$body.Add((Paragraph-Xml '11. 可直接写入论文的方法描述' 'h1'))
$body.Add((Paragraph-Xml '为避免说话人身份、录音条件与对话上下文在训练集和测试集之间泄漏，本研究采用五折双人组交叉验证。我们以 K-EmoCon 的 debate_id 为分组单位，将同一场辩论中的两名参与者及其全部语音片段分配到同一折，因此训练、验证与测试集合在说话人和会话层面均相互独立。每次实验使用三折训练、一折验证和一折测试，并循环五次，使每一折恰好作为测试集一次。所有归一化参数、类别权重及采样策略均仅由当前训练折估计；验证折用于早停与模型选择，测试折仅用于最终评估。我们报告五折 Accuracy、Macro-F1 与 UAR 的均值和标准差，并基于所有折的 out-of-fold 预测计算整体指标与混淆矩阵。' 'callout'))

$body.Add((Paragraph-Xml '12. 参考依据' 'h1'))
$body.Add((Paragraph-Xml 'Park, C. Y. et al. K-EmoCon, a multimodal sensor dataset for continuous emotion recognition in naturalistic conversations. Scientific Data, 2020.（原始数据集与双人辩论结构）' 'body'))
$body.Add((Paragraph-Xml 'CochCeps-Augment, 2024.（在 K-EmoCon 上采用 speaker-independent five-fold cross-validation，保持整名说话人只属于一个折）' 'body'))
$body.Add((Paragraph-Xml 'SGMT, 2026.（采用 participant-pair GroupKFold，强调仅做 leave-one-speaker-out 可能仍保留其对话伙伴而引入泄漏）' 'body'))
$body.Add((Paragraph-Xml '文档中的固定折映射由当前项目 manifest 统计生成；manifest 变化后需重新计算。' 'right'))

$sectPr = '<w:sectPr><w:headerReference w:type="default" r:id="rIdHeader1"/><w:footerReference w:type="default" r:id="rIdFooter1"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="709" w:footer="709" w:gutter="0"/><w:cols w:space="720"/><w:docGrid w:linePitch="360"/></w:sectPr>'
$documentXml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><w:body>' +
    ($body -join '') + $sectPr + '</w:body></w:document>'

$headerXml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
    '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:spacing w:after="0"/><w:jc w:val="left"/></w:pPr>' +
    (Run-Xml 'K-EmoCon 数据集划分方案  |  方法章节建议稿' 17 '667085') + '</w:p></w:hdr>'

$footerXml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
    '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:spacing w:after="0"/><w:jc w:val="right"/></w:pPr>' +
    (Run-Xml '第 ' 17 '667085') +
    '<w:fldSimple w:instr=" PAGE "><w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Microsoft YaHei"/><w:color w:val="667085"/><w:sz w:val="17"/></w:rPr><w:t>1</w:t></w:r></w:fldSimple>' +
    (Run-Xml ' 页' 17 '667085') + '</w:p></w:ftr>'

$contentTypes = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="jpeg" ContentType="image/jpeg"/><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/customXml/itemProps1.xml" ContentType="application/vnd.openxmlformats-officedocument.customXmlProperties+xml"/><Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/fontTable.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.fontTable+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/><Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/stylesWithEffects.xml" ContentType="application/vnd.ms-word.stylesWithEffects+xml"/><Override PartName="/word/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/><Override PartName="/word/webSettings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.webSettings+xml"/><Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/><Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>'

$relsXml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rId4" Type="http://schemas.microsoft.com/office/2007/relationships/stylesWithEffects" Target="stylesWithEffects.xml"/><Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/><Relationship Id="rId6" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/webSettings" Target="webSettings.xml"/><Relationship Id="rId7" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/fontTable" Target="fontTable.xml"/><Relationship Id="rId8" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/customXml" Target="../customXml/item1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/><Relationship Id="rIdHeader1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/><Relationship Id="rIdFooter1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/></Relationships>'

$coreXml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
    '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>K-EmoCon 数据集五折划分方案</dc:title><dc:subject>说话人与会话独立的双人组五折交叉验证</dc:subject><dc:creator>项目方法建议稿</dc:creator><cp:lastModifiedBy>项目方法建议稿</cp:lastModifiedBy><dcterms:created xsi:type="dcterms:W3CDTF">2026-07-20T08:00:00Z</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">2026-07-20T08:00:00Z</dcterms:modified></cp:coreProperties>'

# Preflight XML parse before packaging.
foreach ($candidate in @($documentXml,$headerXml,$footerXml,$contentTypes,$relsXml,$coreXml)) { [xml]$candidate | Out-Null }

Copy-Item -LiteralPath $templatePath -Destination $outputPath -Force
$zip = [System.IO.Compression.ZipFile]::Open($outputPath, [System.IO.Compression.ZipArchiveMode]::Update)
try {
    Replace-ZipEntry $zip 'word/document.xml' $documentXml
    Replace-ZipEntry $zip 'word/header1.xml' $headerXml
    Replace-ZipEntry $zip 'word/footer1.xml' $footerXml
    Replace-ZipEntry $zip 'word/_rels/document.xml.rels' $relsXml
    Replace-ZipEntry $zip '[Content_Types].xml' $contentTypes
    Replace-ZipEntry $zip 'docProps/core.xml' $coreXml
}
finally {
    $zip.Dispose()
}

# Structural QA: package completeness, XML well-formedness, relationship targets, and expected content counts.
$zip = [System.IO.Compression.ZipFile]::OpenRead($outputPath)
try {
    $required = @('[Content_Types].xml','_rels/.rels','word/document.xml','word/_rels/document.xml.rels','word/styles.xml','word/header1.xml','word/footer1.xml')
    foreach ($name in $required) {
        if ($null -eq $zip.GetEntry($name)) { throw "Missing required DOCX part: $name" }
    }
    foreach ($name in @('[Content_Types].xml','word/document.xml','word/_rels/document.xml.rels','word/header1.xml','word/footer1.xml','docProps/core.xml')) {
        $entry = $zip.GetEntry($name)
        $reader = New-Object System.IO.StreamReader($entry.Open(), [System.Text.Encoding]::UTF8)
        $text = $reader.ReadToEnd()
        $reader.Dispose()
        [xml]$text | Out-Null
    }
}
finally {
    $zip.Dispose()
}

$file = Get-Item -LiteralPath $outputPath
Write-Output "DOCX=$($file.FullName)"
Write-Output "SIZE=$($file.Length)"
Write-Output "TABLES=$(([regex]::Matches($documentXml, '<w:tbl>')).Count)"
Write-Output "PAGE_BREAKS=$(([regex]::Matches($documentXml, 'w:type=\"page\"')).Count)"
Write-Output "DEBATE_IDS=$(([regex]::Matches($documentXml, 'p\d+\.p\d+')).Count)"

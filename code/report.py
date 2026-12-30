import csv
import json
import argparse
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

here = Path(__file__).resolve().parent
pkg = here.parent
res = pkg / "results"
fig = pkg / "figures"
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--figures", type=Path, default=fig, help="由 plots.py 生成的插图目录"
    )
    a = p.parse_args()
    fig = a.figures
stats = (fig / "format.txt").is_file() and (fig / "format.txt").read_text(
    encoding="utf-8"
).strip() == "statistics"


def rows(name):
    with open(res / name, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def jsonfile(name):
    return json.loads((res / name).read_text(encoding="utf-8"))


net = jsonfile("conditions.json")["original"]["v3"]
A = WD_ALIGN_PARAGRAPH
C = RGBColor.from_string


def tag(k, **data):
    x = OxmlElement("w:" + k)
    for name, value in data.items():
        x.set(qn("w:" + name), str(value))
    return x


def font(r, pt=11.5, zh="Songti SC", latin="Times New Roman", bold=False, col="171D21"):
    r.font.name = latin
    r.font.size = Pt(pt)
    r.font.bold = bold
    r.font.color.rgb = C(col)
    rp = r._element.get_or_add_rPr()
    f = rp.find(qn("w:rFonts"))
    f.set(qn("w:eastAsia"), zh)
    f.set(qn("w:cs"), latin)
    rp.append(tag("lang", val="en-US", eastAsia="zh-CN"))
    return r


def style(s, zh, latin, size, bold=False, color="000000"):
    s.font.name = latin
    s.font.size = Pt(size)
    s.font.bold = bold
    s.font.color.rgb = C(color)
    prop = s.element.get_or_add_rPr()
    f = prop.find(qn("w:rFonts"))
    for a in list(f.attrib.keys()):
        if "theme" in a.lower():
            del f.attrib[a]
    f.set(qn("w:eastAsia"), zh)
    s.font.underline = False
    for e in s.element.xpath(".//w:pBdr"):
        e.getparent().remove(e)


def fmt(p, line=18.7, pre=0, post=5, align=A.JUSTIFY):
    q = p.paragraph_format
    q.alignment = align
    q.line_spacing = Pt(line)
    q.space_before = Pt(pre)
    q.space_after = Pt(post)
    q.widow_control = True
    pp = p._p.get_or_add_pPr()
    pp.append(tag("snapToGrid", val="0"))
    pp.append(tag("autoSpaceDE", val="0"))
    pp.append(tag("autoSpaceDN", val="0"))
    return p


def para(txt, pre=0, post=5.5, pt=11.5, line=18.5, boldword=None):
    p = fmt(doc.add_paragraph(), line, pre, post)
    if boldword and txt.startswith(boldword):
        font(p.add_run(boldword), pt, "PingFang SC", "Arial", True, "000000")
        txt = txt[len(boldword) :]
    font(p.add_run(txt), pt)
    return p


def title(s):
    p = fmt(doc.add_paragraph(style="Title"), 33, 0, 8, A.LEFT)
    font(p.add_run(s), 23.5, "PingFang SC", "Arial", True, "000000")
    p.paragraph_format.keep_with_next = True
    return p


def head(t, pg=True):
    p = fmt(
        doc.add_paragraph(style="Heading 1"),
        27 if pg else 23,
        0 if pg else 5,
        8 if pg else 5,
        A.LEFT,
    )
    font(p.add_run(t), 17.5 if pg else 15, "PingFang SC", "Arial", True, "000000")
    p.paragraph_format.page_break_before = pg
    p.paragraph_format.keep_with_next = True


def h2(t, pre=6, post=4):
    p = fmt(doc.add_paragraph(style="Heading 2"), 21, pre, post, A.LEFT)
    font(p.add_run(t), 13.2, "PingFang SC", "Arial", True, "000000")
    p.paragraph_format.keep_with_next = True


def note(t, pre=1, post=5, pt=9.4, center=False):
    p = fmt(doc.add_paragraph(), 14.4, pre, post, A.CENTER if center else A.LEFT)
    font(p.add_run(t), pt, "PingFang SC", "Arial", False, "3C515C")
    return p


def chart(name, caption, width=6.54, post=6, pre=3):
    p = doc.add_paragraph()
    p.alignment = A.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(pre)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p._p.get_or_add_pPr().append(tag("snapToGrid", val=0))
    shape = p.add_run().add_picture(str(fig / (name + ".png")), width=Inches(width))
    shape._inline.docPr.set("descr", caption)
    note(caption, pre=0, post=post, center=True)


def table(headers, items, proportions, txtcols=(), pt=10.5, gap=3.5, accent=False):
    n = len(headers)
    tab = doc.add_table(rows=len(items) + 1, cols=n)
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    tab.autofit = False
    prop = tab._tbl.tblPr
    w = prop.find(qn("w:tblW"))
    w.set(qn("w:w"), str(int(WIDTH * 1440)))
    w.set(qn("w:type"), "dxa")
    b = tag("tblBorders")
    for t in ("top", "bottom", "left", "right", "insideH", "insideV"):
        b.append(tag(t, val="single", sz=5, color="D9D9D9"))
    prop.append(b)
    pad = tag("tblCellMar")
    for t, v in (
        ("left", 105),
        ("right", 105),
        ("top", int(gap * 20)),
        ("bottom", int(gap * 20)),
    ):
        pad.append(tag(t, w=v, type="dxa"))
    prop.append(pad)
    widths = [Inches(WIDTH * w / sum(proportions)) for w in proportions]
    for j, wd in enumerate(widths):
        tab.columns[j].width = wd
    for i, data in enumerate([headers] + items):
        row = tab.rows[i]
        tr = row._tr.get_or_add_trPr()
        tr.append(tag("cantSplit"))
        if i == 0:
            tr.append(tag("tblHeader"))
        for j, txt in enumerate(data):
            cell = row.cells[j]
            cell.width = widths[j]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            fill = "253F52" if i == 0 else ("F1F5F7" if i % 2 == 0 else "FFFFFF")
            cell._tc.get_or_add_tcPr().append(tag("shd", fill=fill, val="clear"))
            p = fmt(
                cell.paragraphs[0],
                line=pt + 4,
                pre=0,
                post=0,
                align=A.LEFT if j in txtcols else A.CENTER,
            )
            p.paragraph_format.widow_control = False
            font(
                p.add_run(str(txt)),
                pt if i else pt - 0.15,
                "PingFang SC",
                "Arial",
                i == 0 or (accent and i == len(items)),
                "FFFFFF" if i == 0 else "182C36",
            )
    return tab


def cap(t):
    p = note(t, pre=3, post=4, center=False)
    p.paragraph_format.keep_with_next = True


def hyperlink(p, label, url):
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    r = OxmlElement("w:r")
    rp = tag("rPr")
    rp.append(tag("rFonts", ascii="Arial", hAnsi="Arial", eastAsia="PingFang SC"))
    rp.append(tag("color", val="1F5567"))
    rp.append(tag("sz", val=19))
    rp.append(tag("u", val="single"))
    r.append(rp)
    t = tag("t")
    t.text = label
    r.append(t)
    h.append(r)
    p._p.append(h)


def ref(i, prefix, label, url, suffix=""):
    p = fmt(doc.add_paragraph(), line=13.5, pre=0, post=2.5, align=A.LEFT)
    p.paragraph_format.left_indent = Pt(17)
    p.paragraph_format.first_line_indent = Pt(-17)
    font(p.add_run("[" + str(i) + "]  " + prefix), 9.5, "Songti SC", "Arial")
    hyperlink(p, label, url)
    if suffix:
        font(p.add_run(suffix), 9.5, "Songti SC", "Arial")


doc = Document()
sec = doc.sections[0]
sec.page_height = Inches(11.6929)
sec.page_width = Inches(8.2677)
sec.left_margin = sec.right_margin = Inches(0.83)
sec.top_margin = Inches(0.78)
sec.bottom_margin = Inches(0.78)
sec.header_distance = Inches(0.28)
sec.footer_distance = Inches(0.33)
WIDTH = 6.6077
style(doc.styles["Normal"], "Songti SC", "Times New Roman", 11.5)
for n, size in [("Title", 23.5), ("Heading 1", 17.5), ("Heading 2", 13.2)]:
    style(doc.styles[n], "PingFang SC", "Arial", size, True)
    doc.styles[n].paragraph_format.keep_with_next = True
for t in doc.element.xpath(".//w:docGrid"):
    t.getparent().remove(t)
doc.core_properties.title = "土壤图像五分类与泛化检验"
doc.core_properties.subject = "基于 Soil Types 的多特征融合与跨图库测试"
doc.core_properties.author = "ldy"
doc.core_properties.keywords = (
    "图像分类, 视觉 Transformer, t-SNE, 泛化验证, 图文表征, 迁移学习"
)
doc.core_properties.comments = ""
fp = fmt(sec.footer.paragraphs[0], line=13, pre=0, post=0, align=A.LEFT)
fp.style = doc.styles["Normal"]
fp.paragraph_format.tab_stops.add_tab_stop(Inches(WIDTH - 0.01), WD_TAB_ALIGNMENT.RIGHT)
font(
    fp.add_run("土壤图像五分类与泛化检验\t"), 9, "PingFang SC", "Arial", False, "58666B"
)


def pagefield(p, name):
    r = font(p.add_run(), 9, "PingFang SC", "Arial", False, "58666B")
    field = tag("fldSimple", instr=name)
    r._r.addnext(field)


pagefield(fp, "PAGE")
font(fp.add_run("  /  "), 9, "PingFang SC", "Arial", False, "58666B")
pagefield(fp, "NUMPAGES")


def pct(v):
    return f"{float(v):.2%}"


# 以下正文对应归档的固定实验。先检查关键数字，避免把其他运行的结果套入本次文字。
st = jsonfile("stability.json")
pooled = jsonfile("pooled.json")
speed = jsonfile("benchmark.json")
third = jsonfile("external.json")["unseen"]
assert net["correct"] == 145 and third["v3"]["correct"] == 49
assert abs(st["new"]["v3"]["mean"] - 0.956778523489933) < 1.0e-8
assert jsonfile("from_pixels.json")["same_class"] == 149
assert len(rows("channels.csv")) == 9 and len(rows("occlusion.csv")) == 144

title("土壤图像五分类与泛化检验")
note("作者　ldy　　　　学校　zju", pre=0, post=7, pt=10.7)
para(
    "给定一张土壤照片，判断它属于黑土、煤渣土、红土、泥炭土还是黄土。实验使用 Kaggle 的 Soil Types 图库，比较三层卷积网络与两种特征融合方案。"
)
para(
    "V3 在课程图库五折中判对 145/149 组（97.32%），另做 50 次分层五折，平均为 95.68%。换到包含湿地场景和图文的图库，只判对 49/152 组。误判与复测分析见附录。"
)
chart(
    "samples",
    "图 1　每张照片的像素按亮度从低到高等分八组，柱高为平均亮度，颜色为组内平均色。"
    if stats
    else "图 1　课程图库中的五类照片。每列同属一类，编号与逐图预测表一致。",
)
head("一　样本与划分", False)
para(
    "原始图库有黑土 37 张、煤渣土 30 张、红土 30 张、泥炭土 30 张和黄土 29 张。先比对文件、像素和局部特征，再核对相似图像，将 7 对同源图各并为一组。每组按固定清单选一张代表图训练和计分。其余 7 张保留折外预测，不重复计入分母。"
)
cap("表 1　相同课程图组与相同五折下的结果")
table(
    ["方案", "主要输入", "判对张数", "准确率"],
    [
        ["初始卷积网络", "从课程图学习颜色与纹理", "122 / 149", "81.88%"],
        ["原版 V2", "颜色、三组视觉特征与图文相似度", "145 / 149", "97.32%"],
        ["优化版 V3", "双视觉网络、光照调节和灰度处理", "145 / 149", "97.32%"],
    ],
    [1.45, 3.35, 1.13, 0.95],
    (0, 1),
    10.3,
    3.3,
    True,
)
note(
    "同一张照片的各种版本跟随原图划分。每轮只用训练折拟合分类器，留出折每图取分数最高的一类。"
)
para(
    "优化版保留了原版判对的全部照片。灰度条件下多判对 56 张，同一台电脑处理一批 24 张图的中位耗时从 19.76 秒降至 10.12 秒。这两项是本轮改进最明显的地方。"
)

head("二　从照片到五个分类分数")
h2("提取颜色与图像特征", 0)
para(
    "读取照片时校正方向并转换为 RGB。对全图、中心和按色相与饱和度选取的区域分别计算 7 种颜色量的直方图。每种颜色量分 24 桶，得到 504 个数。三个区域共同描述颜色分布，能减轻局部白底的影响，也可能把手部或其他背景误当成土色。"
)
para(
    "SigLIP 2 和 DINOv3 ViT 各读取 256 × 256 像素的全图、镜像和中心裁剪，按特征块对三幅视图求平均并归一化。两套预训练网络保持固定。每个训练折单独估计特征均值并训练一对一支持向量机。颜色占内积权重的 50%，两个视觉网络各占 25%。"
)
h2("训练原图分类器和光照增强分类器")
para(
    "分类器 A 只看训练原图。分类器 B 同时看原图及变暗、变亮、偏暖和偏冷四种拷贝。两者都采用 C 为 3 的线性支持向量机，五类共需 10 个两两比较。每对的分差先放大 6 倍，再通过双曲正切函数得到软投票。汇总并归一化后，加上 0.70 倍图文相似度方向。"
)
para(
    "另一个二分类器根据视觉特征判断照片是否像经过增益变化的图像。若变化迹象明显，且 B 对前两名的区分更明确，最终分数就会更多地采用 B。若全图饱和度均落在第一个桶内，则改用同一训练折生成的灰度图训练的分类器。以上各步骤都保留五个候选类别。"
)
cap("表 2　主五折的训练与预测记录")
table(
    ["折号", "训练组数", "留出组数", "训练内判对", "V2 留出判对", "V3 留出判对"],
    [
        [r[k] for k in ["fold", "train", "test", "train_right", "v2_right", "v3_right"]]
        for r in rows("training.csv")
    ],
    [0.65, 1.0, 1.0, 1.15, 1.2, 1.2],
    (),
    10.3,
    3.3,
)
note(
    "训练内判对数使用 V3 最终输出计算。每折留出组的数量只与原图组数有关。增强图不增加独立样本数。"
)
h2("为什么减少一个视觉网络")
para(
    "旧版同时运行三个视觉网络。去掉 ConvNeXt 后，两个保留网络仍能从原图中识别 145 组。单独使用 B 时只识别 140 组，说明无条件使用增强分类器会损失部分原图表现。于是保留 A，再依据每张图的外观调整二者的比例。"
)
note(
    "图文相似度使用每类 15 条英文描述。预测程序读取 RGB 像素，不读取类别目录、文件名、图号或图片来源。"
)

head("三　训练规模与四张误判照片")
para(
    "按训练折内的类别比例逐步增加图像。使用 20% 的训练图时，留出准确率为 89.13%，增加到 60% 时为 94.50%，使用全部训练图时为 97.32%。前四档各做五次随机取样，最后一档使用完整训练折。"
)
chart(
    "learning",
    "图 2　学习曲线与折外混淆矩阵。浅色带表示五次取样的范围，矩阵内为图组数。",
)
cap("表 3　五分类逐类结果")
table(
    ["类别", "判对 / 总数", "精确率", "召回率", "F1 值"],
    [
        [
            r["label"],
            f"{r['correct']} / {r['n']}",
            pct(r["precision"]),
            pct(r["recall"]),
            pct(r["f1"]),
        ]
        for r in rows("by_class.csv")
    ],
    [1.15, 1.5, 1.35, 1.35, 1.25],
    (0,),
    10.3,
    3.0,
)
note(
    "宏平均 F1 为 97.39%。精确率以预测为该类的图片为分母，召回率以该类的全部图片为分母。"
)
chart(
    "mistakes",
    "图 3　四张误判照片的颜色与亮度分布。箭头从图库标签指向预测类别。"
    if stats
    else "图 3　四张误判图。箭头从图库标签指向预测类别，两版错在相同四张。",
)
para(
    "B32 和 P05 都有深色碎屑，黑土与泥炭土发生双向误判。B32 的增强分类器本来选了黑土，但它只占最终组合的 7.47%。C20 的褐色基质里夹着浅色颗粒，两个分类器都倾向于泥炭土。P07 的颜色偏浅，模型将它排在红土一侧。"
)
note(
    "以上外观描述来自原图复核。按亮度排序会丢失空间位置，颜色分布只能解释部分误判线索。"
    if stats
    else "图中外观只能解释模型可能利用的线索。仅凭照片无法核验目录标签是否代表真实土壤成分。"
)

head("四　换一种划分还能达到多少")
para(
    "固定主五折后，先复跑原有 30 组划分，再用未参加本轮选择的 50 个随机种子重新分层做五折。每次都重新拟合各折的均值和分类器。每次仍然只评价 149 组照片，因而不能把 50 次结果解释为获得了 7450 个独立土样。"
)
chart(
    "repeated",
    "图 4　每条竖线连接两版在同一次划分上的结果。149 组中至少判对 142 组才超过 95%。",
)
cap("表 4　重复划分与最差一次的表现")
items = []
for key, label in [("historical", "原有 30 次"), ("new", "新增 50 次")]:
    for m, name in [("v2", "V2"), ("v3", "V3")]:
        v = st[key][m]
        items.append(
            [
                label,
                name,
                pct(v["mean"]),
                pct(v["min"]),
                pct(v["max"]),
                f"{v['over_95']} / {v['count']}",
            ]
        )
table(
    ["划分", "方案", "平均值", "最低值", "最高值", "超过 95%"],
    items,
    [1.3, 0.8, 1.12, 1.12, 1.12, 1.22],
    (0,),
    10.25,
    3.2,
)
para(
    "新增 50 次里，优化版有 10 次高于原版、21 次持平、19 次较低，均值低 0.19 个百分点。C20、P05 和 P07 每次都分错，B32 错了 47 次，四组合计占 322 次误判中的 197 次。主五折的 Wilson 95% 区间为 93.30% 至 98.95%，未计入选参和来源偏差。",
    pre=6,
)
h2("让相似照片一起留出")
para(
    "使用不参与分类的 DINOv2 描述照片相似性，再分别聚成 40、65 和 90 个图簇。每次完整留出若干图簇。优化版分别判对 141、143 和 143 组，原版为 141、144 和 143 组。40 簇时两版都只有 94.63%。视觉聚类无法替代按真实采集地点分组。"
)
h2("把最后一轮选择放回训练折")
para(
    "另取新增划分中的前 10 组。对每个外折，只在训练部分用三折比较 20 个融合参数组合，再给留出部分打分。平均准确率为 95.50%，其中 6 次超过 95%。这项检查覆盖最后一轮参数选择，视觉网络和灰度处理仍沿用前期开发确定的结构。"
)

head("五　光照和图像质量的影响")
para(
    "每次只变换本折留出的照片，仍由没有见过这张照片的模型评分。训练阶段见过四种增益变化。新增六种测试条件在确定方案前写入实验计划，分别模拟局部阴影、偏绿光照、逆光雾化、手机缩图压缩、局部裁剪和冷色暗光。"
)
chart(
    "changes",
    "图 5　煤渣土照片 C13 在六种变换后的亮度与颜色分布。各柱含义同图 1。"
    if stats
    else "图 5　对同一张煤渣土照片 C13 施加六种变化。局部裁剪保留右下区域。",
    post=3,
)
chart(
    "conditions",
    "图 6　每项均评价 149 个原图组。左右图横轴范围不同，右图放大了较小的准确率差异。",
)
para(
    "四种训练时见过的增益变化，平均准确率从 90.44% 提至 92.62%。另外四种亮度幂变换和混合色温的均值却从 92.28% 降至 91.95%。改变光照的方式会影响优化效果。"
)
para(
    "新六项的等权均值由 92.06% 提至 92.51%。以原图为单位做 10000 次配对重抽样，差值的 95% 区间为 −1.01 至 1.90 个百分点，尚不能确认平均优势稳定存在。六项全部判对的原图由 117 张增至 122 张。冷色暗光多判对 6 张，缩图压缩少判对 2 张。"
)
h2("灰度图为什么值得单列", 4)
para(
    "转灰度后，颜色线索消失。原版判对 70 组，双分类器融合判对 80 组，加入专门的灰度分类器后判对 126 组，准确率为 84.56%。灰度支路使用了同类变换的训练图，因而这一结果只代表已知的失色条件。"
)
note(
    "原有 12 项平均从 87.98% 提至 91.83%，其中灰度一项贡献很大。所有变化都来自原来的 149 组图片。"
)

head("六　换图库后的实际表现")
para(
    "外部测试沿用课程集 149 个图组拟合的分类器。每一张图必须在五个类别间作答，即使外部图库只收录了其中两类。前两批和补充材料在此前开发中已经查看，本轮也比较了它们的结果。最后一批在 V3 固定后首次评分，后续复测见附录。"
)
cap("表 5　不同来源的配对结果")
table(
    ["来源", "包含的真值", "V2 判对", "V3 判对", "V3 准确率"],
    [
        ["旧外测一", "黑土、红土、黄土", "255 / 291", "264 / 291", "90.72%"],
        ["旧外测二", "黑土、红土", "121 / 133", "120 / 133", "90.23%"],
        ["园艺材料图", "煤渣、泥炭类材料", "26 / 30", "26 / 30", "86.67%"],
        ["新增图库", "泥炭土、红土", "41 / 152", "49 / 152", "32.24%"],
    ],
    [1.25, 2.08, 1.16, 1.16, 1.16],
    (0, 1),
    10.25,
    3.7,
)
note(
    "园艺商品图只是材料外观参照。不同来源收录类别、拍摄方式和样本量不同，表内各行分别报告。"
)
h2("697 个候选文件怎样变成 152 组")
para(
    "从三套图库读取与课程标签相符的目录。先按文件摘要去重，再检查翻转、裁剪、压缩和局部纹理对应关系。最终有 498 个候选与历史资料重叠，45 个属于同组附图，2 个相同画面被赋予不同标签。剔除这些文件后，全部新增代表图都来自 Jenis-jenis tanah。"
)
para(
    "同一图库既有土样照片，也有湿地远景、沟渠、图示和课程文档。按画面主体在计分前分层。标签反映该图被收录的主题，图中可能根本看不到土样。为了保留这种实际差异，三组画面都参与整体评价。"
)
cap("表 6　新增图库按画面内容分层")
table(
    ["画面", "组数", "V2 判对", "V3 判对", "V3 准确率", "触发提示"],
    [
        ["土样近景", "27", "13", "14", "51.85%", "13"],
        ["普通场景", "87", "20", "24", "27.59%", "83"],
        ["图文材料", "38", "8", "11", "28.95%", "38"],
        ["合计", "152", "41", "49", "32.24%", "134"],
    ],
    [1.3, 0.75, 1.05, 1.05, 1.2, 1.1],
    (0,),
    10.3,
    3.2,
    True,
)
para(
    "新增图库的红土判对 29/57，泥炭土只判对 20/95。即使看近景，红土和泥炭土也分别仅判对 8/15 和 6/12。可见远景和图文只解释了部分退化。新图与训练图的相似度较低时，程序会提示补拍，但不会丢弃预测。",
    pre=6,
)
note(
    "新增图库纠正 13 张，同时新增误判 5 张。精确配对检验双侧 p 值为 0.096。缺少同一口径的外部五类实拍数据，无法验证跨地区五分类准确率达到 95%。"
)

head("七　视觉网络前三层的权重")
para(
    "优化版的两套视觉网络都采用 Transformer。这里沿 SigLIP 2 的实际执行顺序，取最先含可学习参数的三个模块。每个模块都用前向钩子核对过。冻结训练意味着这些权重沿用预训练值，本实验只训练后面的分类器。"
)
chart(
    "weights",
    "图 7　三个局部投影核、归一化参数和三行投影权重。投影矩阵的横轴是输入通道，没有空间含义。",
)
cap("表 7　从一张照片经过三层时的张量形状")
table(
    ["模块", "权重形状", "单图输出形状", "作用"],
    [
        ["图块投影", "768 × 3 × 16 × 16", "768 × 16 × 16", "把每块像素转为向量"],
        ["层归一化", "两组 768 维参数", "256 × 768", "调整每个图块的各个通道"],
        ["QKV 投影", "2304 × 768", "256 × 2304", "产生查询、键和值"],
    ],
    [1.1, 1.6, 1.45, 2.25],
    (0, 3),
    9.95,
    3.4,
)
h2("怎么看这些权重")
para(
    "第一层以 16 像素为步长扫描整幅图。图中每个卷积核单独按最大绝对值缩放，灰色对应零。通道 446 的三个颜色分量大体同向，易随明暗改变。通道 24 的不同颜色分量方向不同，可能参与区分偏红和偏绿的区域。"
)
para(
    "第二层对加过位置向量的每个图块做归一化。缩放与偏置作用于通道，没有可画成图像的卷积核。第三层则把 768 维向量投影为三组向量。图中展示了一个查询通道和两个值通道的权重，红色为正、蓝色为负。注意力还要经过后续的点积与归一化才能形成。"
)
note(
    "程序中的具体模块依次为 patch_embed.proj、blocks.0.norm1 和 blocks.0.attn.qkv。通道编号从 0 开始。"
)

head("八　从响应图验证底层特征")
para(
    "把每幅照片划为 16 × 16 个图块，分别计算平均亮度、红绿通道均值差和块内亮度标准差。对每个候选通道，将其 256 个响应与参考量作图内相关。先用第一折的 119 组训练图选择平均正相关最高的通道，再在该折 30 组留出图上复核。"
)
chart(
    "activation",
    "图 8　首行为分块亮度，后三行显示通道 446、56 和 1734。各响应图单独拉伸，浅色表示响应较高。"
    if stats
    else "图 8　首行为输入，后三行分别显示通道 446、56 和 1734。每张响应图按自身分位数拉伸，浅色表示响应较高。",
    width=6.35,
    post=5,
)
cap("表 8　三个通道在两部分图片上的平均空间相关系数")
chosen = [rows("channels.csv")[i] for i in [0, 4, 8]]
table(
    ["层次", "通道", "参考量", "训练折均值", "留出折均值"],
    [
        [
            r["layer"],
            r["channel"],
            r["reference"],
            f"{float(r['train_r']):.3f}",
            f"{float(r['test_r']):.3f}",
        ]
        for r in chosen
    ],
    [0.75, 0.9, 1.35, 1.35, 1.35],
    (),
    10.1,
    3.0,
)
para(
    "B18 和 P16 的手部边缘在第一层最亮，印证了 446 通道对明暗的敏感性。C13 的颗粒区在第三层形成较大片高响应，符合局部反差的解释。第二层的红绿差与第三层的反差相关性都在 0.5 以下，无法把通道简单命名成某一种土壤的专用检测器。",
    pre=5,
)
note("按单图缩放后的亮度不宜跨图片比较。九个候选通道的统计值见 channels.csv。")

head("九　最后一层为什么这样分类")
para(
    "每张留出图最终得到五个分数，下图按黑土、煤渣土、红土、泥炭土和黄土排列。分数最高的一列就是预测类别。分差反映同一张图里第一名相对第二名的领先程度，不能解释成识别正确的概率。"
)
chart(
    "logits",
    "图 9　前五行为正确样本，后四行为误判样本。左侧是图库标签，粗体为该行最高分。",
    width=5.95,
    post=4,
)
para(
    "B32 和 P05 的前两名都在黑土与泥炭土之间，领先分差约为 0.30。C20 的第一名却领先 0.86，仍然分错。即使模型给出较明显的分差，也值得检查照片中的混合基质和拍摄背景。"
)
chart(
    "tsne",
    "图 10　同一组折外五维分数的两次 t-SNE 投影。颜色为真实类别，黑圈表示误判。",
    width=6.36,
    post=4,
)
para(
    "在原始五维空间中，每张图与其五个近邻同类的比例平均为 93.56%。四张错图各自的五个近邻都没有同类。投影后 C20 和 B32 靠近泥炭土，P05 靠近黑土，P07 靠近红土。这些局部现象与五维输出相符。"
)
note(
    "两次投影固定随机种子 42，五近邻可信度分别为 0.994 和 0.993。图的方向、团簇面积和远距离不能直接比较。降维只用来解释分数，不参与模型训练或计分。"
)

head("十　局部遮挡与使用边界")
para(
    "对五张正确图和四张误判图各划分 4 × 4 个区域，每次把一格替换为全图的平均颜色，再算一次预测。记录原来第一名相对其余四类最高分的优势变化。差值为正表示遮住这一区域后原判断变弱，负值表示原判断增强。"
)
chart(
    "occlusion",
    "图 11　上排为分区亮度，下排为遮挡后的优势降幅。方框标出差值最大处，红色表示原判断减弱。"
    if stats
    else "图 11　五张照片的局部遮挡。上图黄框和下图黑框表示差值最大的位置。红色表示原判断减弱。",
)
para(
    "B18 的右侧有手和土样的交界。遮住第三行第四列后，领先幅度下降 0.330，预测从黑土变为泥炭土。C13 遮住任一单格都没有改判。C20 的中部被遮挡后，错误类别的优势最多下降 0.238，仍位居第一。P05 的 16 次局部替换反而都加强了黑土判断。"
)
note(
    "遮挡会同时改变局部纹理和全图颜色分布。它说明模型对某处敏感，不能直接证明该部位决定土壤类型。"
)
cap("表 9　同一设备上的三轮配对测速")
table(
    ["方案", "第 1 轮", "第 2 轮", "第 3 轮", "中位数", "视觉权重"],
    [
        [label]
        + [
            f"{float(r['seconds']):.2f} 秒"
            for r in rows("benchmark.csv")
            if r["version"] == m
        ]
        + [
            f"{speed['median_seconds'][m]:.2f} 秒",
            f"{speed['weight_bytes_' + m] / 1e6:.1f} MB",
        ]
        for m, label in [("v2", "原版"), ("v3", "优化版")]
    ],
    [0.94, 1.07, 1.07, 1.07, 1.07, 1.25],
    (),
    10.0,
    3.4,
    True,
)
note(
    "Apple M5，MPS。每轮独立启动，同批 24 张图交替测量。从读入图像字节后的解码开始，包含视觉权重校验、加载、三视图编码与评分。排除解释器启动、依赖导入、文件下载和写表。"
)
para(
    "视觉权重减少 32.90%，中位耗时缩短 48.77%。为处理光照和失色，分类头从 0.47 MB 增至 1.11 MB，相似度提醒还需 0.88 MB。从原图重新推理的 149 个折外类别与缓存一致，五维分数的最大绝对偏差小于 0.000001。",
    pre=3,
)
h2("适合什么样的照片")
para(
    "建议在自然光下拍摄以土样为主的彩色近景。若新图与训练图的最高相似度低于训练集留一近邻相似度的第 5 百分位，程序会提示补拍。新增图库中，触发提示的 134 组判对 39 组，未触发的 18 组也只判对 10 组。全部图组都计分，跨地区应用仍需实地采样和标签核验。"
)

head("十一　复现方法与数据出处")
h2("按图号核对结果", 0)
para(
    "使用 Python 3.12，先安装 requirements-fast.txt 中的依赖。运行 python code/run.py 可从已经提取的数值特征重新拟合各折分类器。加上 --repeat 复现重复划分与内折选参。加上 --full 可核对图像变换和外部图库结果。附录可用 python extension/code/replay.py 在本地核对。"
)
cap("表 10　主要结果和核对入口")
table(
    ["问题", "文件", "核对内容"],
    [
        ["数据怎样划分", "reference/protocol/manifest.csv", "156 张图的分组与留出折"],
        ["分对了哪些图", "results/predictions.csv", "149 组的类别、分差与五维输出"],
        ["为何改变预测", "results/occlusion.csv", "九张图片共 144 次遮挡"],
        ["换划分是否稳定", "results/splits.csv", "80 次重复与 3 组相似簇划分"],
        [
            "换图库能否迁移",
            "results/external_predictions.csv",
            "各来源逐图得分和画面分层",
        ],
        ["如何核对新图库", "protocol/audit/groups.csv", "697 个候选的取舍与同源关系"],
        [
            "早期与末层分析",
            "results/channels.csv 和 tsne.csv",
            "通道相关系数与两个投影坐标",
        ],
    ],
    [1.30, 2.73, 2.47],
    (0, 1, 2),
    9.15,
    3.0,
)
h2("参数与验证范围")
para(
    "两套彩色分类器各自归一化。二元分类器输出越大，越倾向于采用增强分类器。其输出先减 0.75，再加上增强与原图两者领先分差之差的一半。所得数值乘 2，经过 sigmoid 函数得到 B 的组合权重。灰度支路使用 0.15 的颜色权重、3 倍软投票系数和 0.25 的图文权重。"
)
para(
    "图库清单、预先规定的测试条件与参数见 protocol 目录。五折结果用于课程实验比较。旧图库、灰度与四种增益变换曾参与开发，不能用作全新盲测。V3 未用外测图片拟合支持向量机。公开预训练网络可能见过相似图片。"
)
h2("资料来源")
ref(
    1,
    "Prasansha Satpathy. ",
    "Soil Types",
    "https://www.kaggle.com/datasets/prasanshasatpathy/soil-types",
    "，第 1 版。课程图库与分块统计的来源。"
    if stats
    else "，第 1 版。课程图库与本报告中的土样照片。",
)
ref(
    2,
    "AI4A Lab. ",
    "Comprehensive Soil Classification Datasets",
    "https://www.kaggle.com/datasets/ai4a-lab/comprehensive-soil-classification-datasets",
    "，仅选取原始目录中的同名类别。",
)
ref(
    3,
    "Naily Syarifah. ",
    "Jenis-jenis tanah",
    "https://www.kaggle.com/datasets/nailym151dsy1329/jenis-jenis-tanah",
    "，第 1 版。新增图库的泥炭土与红土目录。",
)
ref(
    4,
    "Google DeepMind. ",
    "SigLIP 2",
    "https://arxiv.org/abs/2502.14786",
    "，2025。图像编码与图文表征。",
)
ref(5, "Meta. ", "DINOv3", "https://arxiv.org/abs/2508.10104", "，2025。视觉特征提取。")
ref(
    6,
    "L. van der Maaten, G. Hinton. ",
    "Visualizing Data using t-SNE",
    "https://www.jmlr.org/papers/v9/vandermaaten08a.html",
    ". JMLR, 2008, 9, 2579–2605.",
)
note(
    "资料核对日期为 2026 年 12 月 29 日。其余图库、模型版本和文件摘要见两份 SOURCES.md 与权重清单。",
    pre=4,
)

# 附录只汇总已保存的开发集预测，未加入独立新测试样本。
records = rows("../extension/results/metrics.csv")
by_test = {(r["library"], r["version"]): r for r in records}
target = by_test["unseen", "V4"]
assert (target["hits"], target["n"], target["corrected"], target["new_errors"]) == (
    "132",
    "152",
    "87",
    "4",
)
assert [
    int(by_test["unseen", v]["hits"]) for v in ("V3", "visual", "compact", "V4")
] == [49, 126, 129, 132]
assert int(by_test["earlier", "V4"]["hits"]) == 428
assert int(by_test["course", "V4"]["hits"]) == 145
head("附录　换图库后，哪些错误可以纠正")
h2("同一类土，画面主体变了", 0)
para(
    "课程照片大多直接拍摄土样。新增图库只有红土、泥炭土两个目录，152 组中有 125 组以场景或图文为主。V3 的 103 次误判中，72 次把图片归入其余三类，另有 31 次混淆了红土与泥炭土。复测仍要求模型在五类中作答，全部图片都参与计分。"
)
h2("增加场景和文字线索")
para(
    "V4 保留 V3 的判断，用 SigLIP 2 SO400M 衡量照片与土样、地貌及环境描述的相似度。画面越像远景，或与课程图差异越大，模型越依赖环境线索。辅助分类器使用课程图和另行去重的 275 张训练图。复测图库未参与分类器拟合。"
)
para(
    "当图片上的文字只提及一种土类时，给相应类别加分。另有 18 组图文特征明显且分类分差较小，加入 Qwen3-VL 的判断。表 11 列出每一步的判对组数。"
)
cap("表 11　同一批 152 组的分步复测结果")
parts = []
for key, label in [
    ("近景", "土样近景"),
    ("场景", "普通场景"),
    ("图文", "图文材料"),
    ("unseen", "合计"),
]:
    last = by_test[key, "V4"]
    parts.append(
        [
            label,
            last["n"],
            *[by_test[key, kind]["hits"] for kind in ("V3", "visual", "compact", "V4")],
            pct(last["accuracy"]),
        ]
    )
table(
    ["画面", "组数", "V3", "加场景", "再加文字", "V4", "V4 准确率"],
    parts,
    [1.14, 0.62, 0.62, 0.8, 1.0, 0.62, 1.2],
    (0,),
    10.1,
    3.7,
    True,
)
note(
    "各列按同一组图片计数。加场景一列同时引入更大的视觉编码器和辅助分类器，无法单独估计各自贡献。",
    pre=5,
)
h2("场景改善最多，近景仍有困难")
para(
    "与 V3 相比，V4 纠正了 87 组，又错了原本判对的 4 组。普通场景净增 56 组，其中有 23 组泥炭土原先误判为红土。土样近景仍有 7/27 组分错。例如 NLS0109 原来正确识别为泥炭土，复测变成红土。"
)
para(
    "课程五折仍为 145/149，原有三批外部图片由 410/454 提至 428/454，新增图库由 32.24% 提至 86.84%。由于已根据这批图片的错误改进方法，而且图中文字可能直接给出类别，复测只能说明本批图片上的改进。验证跨图库准确率能否达到 95%，仍需独立采集的五类土样照片。"
)
note(
    "在 extension 目录下，逐图变化见 results/predictions.csv，辅助图来源见 protocol/aux_sources.csv。",
    pre=5,
)

if __name__ == "__main__":
    a.out.parent.mkdir(exist_ok=True, parents=True)
    doc.save(a.out)

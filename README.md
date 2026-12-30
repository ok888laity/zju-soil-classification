# ZJU 土壤图像五分类与泛化检验

**作者** ldy · **学校** zju

使用 [Soil Types](https://www.kaggle.com/datasets/prasanshasatpathy/soil-types) 完成五分类课程实验。输入一张照片，模型给出黑土、煤渣土、红土、泥炭土和黄土的五个分数。本仓库为个人课程项目。

[阅读 12 页报告](土壤图像五分类与泛化检验.pdf) · [下载 Word](土壤图像五分类与泛化检验.docx) · [逐图预测](results/predictions.csv) · [误判明细](results/errors.csv) · [数据来源](SOURCES.md)

[按步骤运行实验笔记本](土壤分类复现实验.ipynb) · [查看离线结果页文件](results/index.html)

下载仓库后，用浏览器打开本地的 `results/index.html`。可按类别、误判和拍摄条件筛选图组，点击混淆矩阵或 t-SNE 散点查看每张图的预测。结果页无需联网。

**课程图库分组五折的准确率为 97.32%（145/149）。** 另做 50 次分层五折，平均准确率为 95.68%。原始 156 张照片按同源关系合并为 149 组，每组只计一次。

## 跨图库测试与同批复测

| 评估样本 | V3 | V4 复测 | 结果适用范围 |
| --- | ---: | ---: | --- |
| 课程图库五折 | 145/149（97.32%） | 145/149（97.32%） | 每组只由训练时未见过该组的模型打分 |
| 原有三批外部图片 | 410/454（90.31%） | 428/454（94.27%） | 已用于比较方案，各来源只覆盖部分标签 |
| 新增图库 | 49/152（32.24%） | 132/152（86.84%） | 首次测试后已查看错例，在相同图片上改进与复测 |

新增图库仅含红土和泥炭土，152 组里有 125 组是场景或图文。V4 在 V3 的基础上加入环境描述、辅助分类器和图片中的文字线索，纠正 87 组，同时新增 4 组误判。其中普通场景由 24/87 提升到 80/87。所有图片均从五类中选择，全部计分。

**86.84% 是同批复测结果。** 模型改进参考过这批图片的错误，图中文字也可能直接给出类别。尚无独立数据证明跨图库五分类达到 95%。

[附录方法与来源](extension/README.md) · [逐图变化](extension/results/predictions.csv) · [分类别统计](extension/results/classes.csv) · [分组指标](extension/results/metrics.csv)

运行 `python extension/code/replay.py` 可用保存的分支输出离线核对 755 组预测和六张结果表。主实验、离线结果页和新照片预测命令使用 V3。V4 复测见报告第 12 页和实验笔记本附录。

![使用不同训练集规模的学习曲线和五折混淆矩阵](figures/learning.png)

## 从 V2 到 V3 的改进与限制

| 检验 | 原方案 V2 | 优化版 V3 | 如何理解 |
| --- | ---: | ---: | --- |
| 固定五折 | 145/149 | 145/149 | 两版错在同四组，V3 宏平均 F1 为 97.39% |
| 新增 50 组分层五折 | 95.87% | 95.68% | V3 有 40 次超过 95%，最低 92.62% |
| 灰度变换 | 70/149 | 126/149 | 训练折加入灰度专用分类器 |
| 六种新拍摄变化的等权均值 | 92.06% | 92.51% | 按原图重采样，提升的 95% 参考区间为 −1.01 至 +1.90 个百分点 |
| 历史外部图库一 | 255/291 | 264/291 | 仅黑土、红土和黄土 |
| 历史外部图库二 | 121/133 | 120/133 | 仅黑土和红土 |
| 园艺材料图 | 26/30 | 26/30 | 商品名只作外观参考 |
| [新增图库](https://www.kaggle.com/datasets/nailym151dsy1329/jenis-jenis-tanah) | 41/152 | 49/152 | 场景和图文占 125 组，其余近景中 V3 判对 14/27 |
| 24 张照片推理中位耗时 | 19.76 秒 | 10.12 秒 | Apple M5、MPS，三轮配对，含校验、加载、解码和推理 |
| 视觉模型文件 | 1064.6 MB | 714.3 MB | 去掉 ConvNeXt，减少 32.90% |

初始三层 CNN 在同一课程划分上判对 122/149。V3 主要改进灰度识别和速度，原图表现与 V2 持平。六种新变化中全部答对的图组从 117 增到 122。照明、视角与外部来源仍会影响准确率。

主五折的四组误判在重复实验中也很突出。新增 50 次划分里，煤渣土 C20 和泥炭土 P05、P07 每次都分错，黑土 B32 分错 47 次。四组共占全部 322 次错判中的 197 次。建议优先核对这些照片中的背景、混合材料和目录标注。原始标签与计分均保留。[逐次验证记录](results/split_predictions.csv)

原始 156 张照片按同源关系归入 149 组，各组只计一张。所有变体跟随原图进入同一折。训练仅用该折的训练图，每组只接受对应留出模型的打分。完整的 149 组全量模型只用于新照片或外部测试。所有测试始终在五类中选择，文件名、目录、来源和真值均不进入特征。目录标签未经土壤学鉴定。

[实验计划](protocol/plan.md) · [模型与评估约定](protocol/freeze.md) · [新增图库筛选规则](protocol/newprotocol.md) · [分组清单](reference/protocol/manifest.csv) · [697 个外测候选](protocol/audit/groups.csv)

## 用缓存重训和复核

建议使用 Python 3.12。在仓库根目录执行以下命令，macOS 和 Linux 可直接使用。Windows 在 PowerShell 下用 `.\.venv\Scripts\Activate.ps1` 激活环境。

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-fast.txt
python code/run.py
~~~

默认命令重新拟合五个留出模型和全量分类器，生成学习曲线、五维分数及 t-SNE 坐标。使用仓库内的数值特征，无需原图、联网或 GPU。输出写入新建的 `work/run-*/`，其中 `verified.json` 给出复算检查。请保留 Python 断言。

| 命令 | 额外检查 |
| --- | --- |
| `python code/run.py --repeat` | 30 组历史划分、50 组新划分、3 种整簇留出及 10 次外折内选参 |
| `python code/run.py --full` | 包含前项，另算 18 项图像变换和 4 批外部对照，逐行核对分类结果 |
| `python extension/code/replay.py` | 从保存的分支输出重算附录分类得分，核对逐图及分组统计 |
| `python code/newaudit.py` | 从摘要与匹配记录重建新增图库分组，核对重复、冲突和保留数 |
| `python -m unittest discover -s tests -v` | 检查留出数据隔离、输入校验、灰度路由、顺序一致性及逐图分数 |
| `python code/viewer.py --out work/index.html` | 用逐图预测记录重新生成离线结果页 |

本仓库支持 `--full`。课程提交压缩包精简了部分特征，可运行默认命令和 `--repeat`。附录只需运行独立的复核命令。每个复算目录独立，指定 `--out` 时请使用新目录。

如需逐节执行笔记本，可在同一环境内另装 JupyterLab 和 ipykernel，运行 `python -m jupyterlab` 后打开 `土壤分类复现实验.ipynb`。笔记本重训主五折，并从明细表重新统计泛化结果。

## 预测新照片

~~~bash
python -m pip install -r requirements.txt
python code/predict.py --fetch
python code/predict.py "photo.jpg" --save work/new.csv
~~~

将 `photo.jpg` 换成照片路径或目录。程序首次通过 `curl` 从上游获取两组视觉权重，核对 [版本和 SHA-256](reference/protocol/weights.json)，缓存到 `reference/data/weights/`。后续预测可离线运行。可指定 `--device cpu`、`--device mps` 或 `--device cuda`。macOS 配置好依赖和权重后也可双击 `预测新照片.command`。

五个分数只表示同一张图内的相对排序，未校准成概率。模型会标出接近灰度或与训练图外观差异较大的照片，提示不影响预测和计分。建议优先使用自然光下清晰、土样占画面大部分的近景。

模型对每张待测图计算最接近的训练图相似度，低于训练图留一近邻相似度的第 5 百分位时提示补拍。新增图库触发提醒的 134 组中判对了 39 组，未触发的 18 组中也只判对 10 组。提醒仅用于检查拍摄条件，不能用来保证预测可靠。[查看相似度提醒的检验结果](results/similarity.csv)

## 网络学到了什么

V3 冻结 SigLIP 2 B/16 与 DINOv3 ViT-B/16，共用原图、翻转和中心裁剪三个视图。将视觉特征、颜色直方图和文本相似度用于分类。一个支持向量机使用原图，另一个还看四种增益变换。预测时按光照变化迹象与两者的领先分差组合，极低饱和度图片另走灰度分支。具体公式见 [robust.py](code/robust.py)。

![前三个含可学习参数的模块及其权重](figures/weights.png)

对 SigLIP 2 的图块投影、首个归一化层和注意力 QKV 投影分别取权重与输出。从第一折 119 组训练图选择通道，在其余 30 组上复核空间相关性。通道 446 对亮度最敏感，通道 56 与红绿差、通道 1734 与局部反差的关系更弱。[九个通道的统计](results/channels.csv)

![五类样本的输入亮度或样本图及三个通道的激活图](figures/activation.png)

最终解释使用折外五维分数。t-SNE 只展示局部关系，黑圈标出误判。另对 9 张图各做 16 次局部遮挡，检查预测分差的变化。[五维输出](results/predictions.csv) · [两组坐标](results/tsne.csv) · [144 次遮挡](results/occlusion.csv)

![同样的五维分数在两种困惑度下的 t-SNE](figures/tsne.png)

## 从原图重建

公开版使用亮度、颜色分布和响应图展示课程样本，原始照片和预训练网络原件保留在上游。下载前请查阅 [本轮来源](SOURCES.md) 与 [历次数据和模型说明](reference/SOURCES.md)。按以下命令可在本地恢复带原图的报告。先安装完整依赖并完成 `python code/predict.py --fetch`。重绘需要中文字体，如苹方、微软雅黑或 Noto Sans CJK SC。

~~~bash
python reference/code/assets.py course
python code/interpreting.py --out work/details layers
python code/pixelcheck.py --out work/details
python code/plots.py --layers work/details --out work/figures
python code/report.py --figures work/figures --out work/report.docx
~~~

在 `plots.py` 的命令末尾加 `--statistics` 可生成与公开报告相同的统计图。直接运行 `python code/report.py --out work/report.docx` 可用现有插图生成 Word。`python code/benchmark.py --out work/speed` 还需 V2 使用的第三组视觉权重，运行 `python reference/code/assets.py images` 可获取。

<details>
<summary>可选的全部原始数据重编码步骤</summary>

下列命令下载数 GB 的照片与模型，需要网络和较长的推理时间。第三方图片链接或上游文件如已变动，程序会停止并提示版本校验问题。不同硬件可能产生浮点差异，仓库附带的冻结数值特征用于复核原实验。

~~~bash
python reference/code/assets.py course images split text external proxy extra
python reference/code/encode.py course text stress external proxy --out work/raw
python reference/code/lighting.py encode --cache work/raw
python reference/code/transfer.py encode --cache work/raw
python code/challenge.py --out work/extra
python code/newdata.py download
python code/newdata.py encode --out work/extra
python code/run.py --full --cache work/raw --cache3 work/extra --atol 1e-5
~~~

</details>

<details>
<summary>复核历史分组与三层 CNN 对照</summary>

按以下顺序复查三批数据的分组决定。默认读取已归档的证据，不需要下载图片。

~~~bash
python reference/code/audit.py
python reference/code/audit_extra.py
python code/newaudit.py
~~~

若已准备原始数据和完整依赖，可用以下命令重新计算第一批图片的镜像匹配，重新训练初始三层 CNN，并用其全量模型复算历史外部图和园艺材料图。各阶段输出均在工作目录下。V3 的主流程直接使用固定图组与历史对照表，无需执行这几步。

~~~bash
python reference/code/assets.py course external proxy
python reference/code/audit.py --rescan work/mirror --mirror
python reference/code/v1/train.py
python reference/code/baseline.py --out work/v1_external
~~~

</details>

## 结果的适用范围

同一批图片的重复划分反映划分敏感性。最后一轮 20 个候选参数组合在外折内重选，10 次均值为 95.50%，前期网络和灰度设计已经固定。历史外测参与过方案比较，新增图库在 V3 确定后首次评分，后续用于 V4 的错误分析和复测。三库共 697 个候选，剔除 498 个与既有图库重叠的文件、45 个同组附图和 2 个标签冲突后，实际只有一个图库贡献 152 组。缺少独立覆盖这五类的实地数据，结果仅供课程图像分类与方法研究参考。


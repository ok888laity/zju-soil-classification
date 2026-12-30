# 附录复核说明

**作者** ldy · **学校** zju

报告第 12 页比较同一批图片在分析误判前后的表现。课程作业的训练和预测由根目录的 [主程序](../code/run.py) 完成。本目录只复核附录。无需下载额外模型或图片。

## 核对逐图结果

在解压后的项目根目录安装 requirements-fast.txt 中的依赖，再运行以下命令。

~~~bash
python extension/code/replay.py
~~~

[复核程序](code/replay.py) 从 branches.npz 读取冻结的分支输出，先算五类得分，再读取标签和画面类型。它逐项对照主报告的 V3 分数，并检查附录的逐图预测、错例、分组指标、逐类统计、混淆矩阵与分差筛选表。归档中保留了 149 组课程折外预测及 606 组外部图像预测。

| 图库 | V3 判对 | V4 复测判对 | 样本的使用方式 |
|---|---:|---:|---|
| 课程五折 | 145/149 | 145/149 | 每张课程图片由未用本组训练的模型评分 |
| 原有三批外部图 | 410/454 | 428/454 | 在开发过程中已查看 |
| 新增图库 | 49/152 | 132/152 | V3 固定后首次评分，V4 改进前已分析错误 |

新增图库收录了 57 组红土与 95 组泥炭土。所有方法始终在五个类别中选择，并按全部图组计分。数据表沿用首次测试的代号 unseen。V4 的 86.84% 属于同批复测，无法用于估计未见图库上的准确率。

## 表 11 的四列预测

- V3 使用[课程折外预测](../results/predictions.csv)和[外部图库的逐图得分](../results/external_predictions.csv)。
- visual 用图像与短语的相似度估计近景、场景和图文的权重，再混合局部纹理、环境描述和辅助分类器的得分。
- compact 对图中文字做识别。只命中一种土类关键词时，才给该类别加分。
- V4 对图文特征明显、前两类分差较小的样本引入视觉语言模型。其权重达到 0.1 的有 18 组。五维相对分数没有经过概率校准。

[融合公式](code/fusion.py)对应上述过程。[逐图表](results/predictions.csv)中 close、no_aux 和 no_ocr 是用于比较组件作用的分支。[汇总表](results/metrics.csv)按图库、场景和版本统计。[分差筛选](results/selective.csv)中的 95、97、99 为选择阈值时设定的目标，只针对保留部分。筛选会降低覆盖率，正文没有用筛选后的比例代替全体图片的准确率。

## 特征和来源

[图组清单](protocol/development.csv)按行与分支数组一一对应。类别列 B、C、L、P、Y 分别代表黑土、煤渣土、红土、泥炭土和黄土。输入包含原有分数 v3、训练集最大相似度 similarity、场景与文档的权重 far 和 document、纹理与语义相似度 texture、nouns、topic、辅助分类器分数 aux、识别的关键词计数 hits 和图文分数 vl。图组号只用于对齐数据。

辅助分类器以课程训练折和另行去重的 275 张 Flickr 图片拟合，未用 606 组外测图拟合。各类别的辅助图片总权重是课程图片的二分之一。附有[训练算法](code/auxiliary.py)、[训练清单](protocol/training_aux.csv)和[辅助图来源](protocol/aux_sources.csv)。在已保存的分支输出上复算时无需重训辅助分类器。

图像和[分类短语](protocol/phrases.json)使用 [SigLIP 2 SO400M](https://huggingface.co/google/siglip2-so400m-patch14-384) 提取特征。图片中的文字由 Apple Vision 识别，图文判断用 [Qwen3-VL-4B-Instruct 4bit](https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-4bit)。[模型版本清单](protocol/weights.json)给出归档版本与文件摘要。本包省略附录使用的原图、完整中间向量和大模型权重，离线复核从已保存的分支输出开始。

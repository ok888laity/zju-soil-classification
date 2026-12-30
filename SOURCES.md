# 土壤分类实验的数据与方法

访问与原始资料核对日期为 2026 年 12 月 29 日。准确率均由本项目的脚本计算。类别采用图库目录名称，仅表示图像标签。

## 训练照片与旧对照

- [Soil Types](https://www.kaggle.com/datasets/prasanshasatpathy/soil-types)（Prasansha Satpathy，第 1 版）。原始 156 张，计分 149 组。Kaggle 许可字段为 Data files © Original Authors。原始照片权利归原作者。公开报告展示颜色、亮度、网络响应和得分统计，下载原始数据后可在本地重建照片示例。
- 旧两批外测、园艺材料图、视觉模型发布地址及版本说明见 [原实验来源](reference/SOURCES.md)。固定权重摘要见 [权重清单](reference/protocol/weights.json)。优化版只在新图推理时加载 SigLIP 2 B/16 与 DINOv3 ViT-B/16，DINOv2 仅做查重和分组。
- [SigLIP 2 图像权重](https://huggingface.co/timm/vit_base_patch16_siglip_256.v2_webli)、[SigLIP 2 文本编码器](https://huggingface.co/google/siglip2-base-patch16-256)、[DINOv3 ViT](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m)。图文提示在 [prompts.json](reference/protocol/prompts.json)。文本向量随分类器提供。

## 新增外测候选

三个第 1 版压缩包均实际取得。按下表读取目标目录，原图、模型发布方的完整预训练权重及私有访问凭据不随仓库分发。原始文件下载地址、版本和摘要见 [assets.json](protocol/audit/assets.json)。筛选理由见 [查重与分层说明](protocol/audit/notes.md) 和 [逐文件清单](protocol/audit/groups.csv)。

| 来源 | 实际读取 | 筛选结果 |
| --- | --- | --- |
| Naily Syarifah，[Jenis-jenis tanah](https://www.kaggle.com/datasets/nailym151dsy1329/jenis-jenis-tanah) | Tanah Gambut、Tanah Laterit 各 120 个 | 与既有图库重叠 41 个，同组附图 45 个，标签冲突 2 个，保留 152 组 |
| Jhislaine Matchouathé，[SOIL TYPES DATASET](https://www.kaggle.com/datasets/jhislainematchouath/soil-types-dataset) | Black Soil 目录 344 个 | 全部与之前的候选图重叠 |
| Chennareddy Lakshmi narasimham，[Soil-Dataset](https://www.kaggle.com/datasets/simham228/soil-dataset) | Black Soil 61 个、Laterite Soil 52 个 | 113 个均与既有图像相同或疑似同源，全部排除 |

以来源目录作近似参考。Tanah Gambut 译为泥炭土，Tanah Laterit 译为红土。最终仅一个新增图库贡献可计分图片，含场景、文档、图示和样品近景。这批材料只能验证部分标签的跨图库迁移。新增审计没有对每张图做理化鉴定，也无法排除预训练模型接触过公开图像。

## 统计与可视化

- [支持向量分类](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)、[分层图组交叉验证](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) 与 [嵌套交叉验证](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) 对应实际使用的工具和评估步骤。
- L. van der Maaten 与 G. Hinton，2008，[Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html)。仅对折外五维分数降维。图中的类别来自目录标签，坐标不参与分类。
- 比例区间用 Wilson 公式。配对错分变化用双侧二项检验表示精确 McNemar 检验。六种新变换按原图整体重抽 10000 次。重复测量共享原图和训练数据，区间与检验均作描述性参考。

## 跨图库复测附录

复测沿用上述图库，样本范围和分组见[开发集清单](extension/protocol/development.csv)。辅助训练所用的 275 张图片在[来源表](extension/protocol/aux_sources.csv)中逐条给出来源页面和文件摘要。有关 SigLIP 2 SO400M、Apple Vision 和 Qwen3-VL 的用途，见[附录复核说明](extension/README.md)及[模型版本](extension/protocol/weights.json)。仓库提供逐图分支输出及融合代码，省略原始照片和预训练权重。

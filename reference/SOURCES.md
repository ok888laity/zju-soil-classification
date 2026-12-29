# 数据、权重与方法来源

本次访问日期为 2026 年 12 月 29 日。分数由本地训练和推理得到。网页或论文仅用于识别数据来源、核对方法和模型版本。目录标签只表示图片在该集合中的归属，不等同于经过土壤学检验的样品结论。

## 课程数据和跨图库测试

- Prasansha Satpathy 的 [Soil Types](https://www.kaggle.com/datasets/prasanshasatpathy/soil-types) 第 1 版。完整读取 156 个文件，课程图册、实验报告和离线结果页的图片均来自这里。分组和每张图的文件摘要见 `protocol/manifest.csv`。课程作业使用，图片权利归相应权利人。
- AI4A Lab 的 [Comprehensive Soil Classification Datasets](https://www.kaggle.com/datasets/ai4a-lab/comprehensive-soil-classification-datasets) 第 1 版。元数据列为 CC BY-NC-SA 4.0，参考[数据集说明](https://github.com/Phantom-fs/Soil-Classification-Dataset)和[许可说明](https://creativecommons.org/licenses/by-nc-sa/4.0/)。取原始目录 `Orignal-Dataset` 下的 Black_Soil、Laterite_Soil、Yellow_Soil。没有用合成图片，没有将 Red_Soil 合并成 Laterite_Soil。543 个候选中 59 个与课程照片疑似同源，193 个为同组附图。291 个保留组用于第一次外测，后续才作为新增训练来源。实验做过缩放、特征提取及查重，衍生数据在本课程非商业场景中按同样条件使用。逐图出处见 `protocol/external.csv`。
- 配套论文按提供方题录引用。Farhan Sheth, Priya Mathur, Amit Kumar Gupta, Sandeep Chaurasia. [An advanced artificial intelligence framework integrating ensembled convolutional neural networks and Vision Transformers for precise soil classification with adaptive fuzzy logic-based crop recommendations](https://doi.org/10.1016/j.engappai.2025.111425). *Engineering Applications of Artificial Intelligence*, 2025, 111425. 使用数据说明中的引用信息，未以阅读全文作为实验依据。

## 第二批外测

第一批外部检验仍限 ai4a-lab。后续五个数据集分别取得指定版本的压缩包和元数据，用途只限图像比对和追加外测，不作分类器训练。下面的样本数为依据全体候选的跨库匹配统一分组后，分配到相应图库的代表图数。未重新下载合集中每个上游来源的独立完整版本。

- Naive-datamodel，Soil DataSet，第 2 版。[原始页面](https://www.kaggle.com/datasets/naivedatamodel/soil-dataset)。复核 Black Soil，68 个文件，保留 42 张。
- Colabsss，Multiclass Soil Image Dataset，第 1 版。[原始页面](https://www.kaggle.com/datasets/colabsss/multiclass-soil-image-dataset)。复核 Black Soil，268 个文件，保留 42 张。
- Faisal Khan，Soil Image Classification，第 1 版。[原始页面](https://www.kaggle.com/datasets/faisalkhaan/soil-image-classification)。复核 Black Soil，154 个文件，保留 35 张。
- Sahda Huwaidah Estiningtyas，Jenis Tanah，第 1 版。[原始页面](https://www.kaggle.com/datasets/sahdahuwaidah/jenis-tanah)。复核 06-Laterit 下的 laterit 系列，110 个文件，保留 10 张。
- Matshidiso，Soil types，第 1 版。[原始页面](https://www.kaggle.com/datasets/matshidiso/soil-types)。复核 Laterite soil，29 个文件，保留 4 张。
- fuadkahfi，[dataset tanah](https://www.kaggle.com/datasets/fuadkahfi/dataset-tanah)。仅核对页面题名及 Jenis Tanah 元数据的上游署名，外测使用的是 Jenis Tanah 中的 06-Laterit 系列。

629 个文件中，173 个命中或疑似命中已知图库，323 个为同组附图。测试 133 张，黑土 119 张、红土 14 张。清单、源文件哈希和查重理由见作业目录 protocol/extra。没有把这两类称为全五类独立验证。

各候选库元数据的许可字段依次为 GPL 3、CC0、Unknown、MIT、Unknown。压缩包中不再分发来自这些图库的原始照片。上游对再利用的许可须分别核对。

## 冻结表征

[SigLIP 2](https://arxiv.org/abs/2502.14786)、[DINOv3](https://arxiv.org/abs/2508.10104)、[DINOv2](https://arxiv.org/abs/2304.07193) 和 [Perception Encoder](https://arxiv.org/abs/2504.13181) 的题录与摘要用于选择表征。模型标识、提交版本、文件大小、SHA-256 在 `protocol/weights.json`。程序读取对应模型仓库的公开参数，未更新深度编码器。文本词表和配置摘要在 `protocol/tokenizer.json`。

- [timm/vit_base_patch16_siglip_256.v2_webli](https://huggingface.co/timm/vit_base_patch16_siglip_256.v2_webli/tree/ac4cc431026674dcac29e34a00d3bd2048390eb3) 用于图文视觉编码。
- [timm/vit_base_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/tree/c6a5fb7d12bbd3cf3b0079253141c3332aaed7da) 用于自监督 ViT 表征。
- [timm/convnext_base.dinov3_lvd1689m](https://huggingface.co/timm/convnext_base.dinov3_lvd1689m/tree/8e953102486d832f58e073cb4080f04001bb71ca) 用于自监督卷积表征和底层可视化。
- [timm/vit_base_patch14_dinov2.lvd142m](https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m/tree/4685c99dabffe5affac90bd99dbffd25801ae58d) 用于相似图分组。
- [google/siglip2-base-patch16-256](https://huggingface.co/google/siglip2-base-patch16-256/tree/3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab) 用于文本编码与分词。
- [timm/vit_pe_core_base_patch16_224.fb](https://huggingface.co/timm/vit_pe_core_base_patch16_224.fb/tree/0f9fb1eea04d135faa1f15af05734fb996fcaf94) 用于最后一轮候选组合。

## 方法

- [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html) 和 [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) 的 API 页面用于核对核矩阵、两两决策及分组划分方式。加权特征、双曲正切投票、颜色直方图和文本权重由当前实验定义。
- [嵌套与非嵌套交叉验证示例](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)用于核对内折选参和外折计分的独立性。[NIST 比例区间](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)用于计算 Wilson 参考区间。交叉验证各折模型训练集重叠，不能把区间解释为性能保证。
- [Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html) 的题录和摘要、[How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) 的示例用于理解局部邻域、困惑度和读图局限。输入是五个未经概率化的折外类别分数。

## 园艺材料补充测试

每张图片的来源页、直接地址、保留状态、同源代表与摘要见 `protocol/audit/proxy_candidates.csv`。读取页面相关商品描述和图片，使用网页商品名作为材料外观参考，不当作独立土壤标定。以下仅列有计分样本的来源网页，不附原图。公开网页的图片将来可能更新，摘要变化时脚本会停止使用。已有冻结缓存可供复核。

- [Washed Cinder for Plants 5 kg – 2–4 mm | Alkarty](https://www.alkarty.com/Washed-cinder-for-plants-5kg-2-4mm)，煤渣，1 张。
- [Cinder | Buy Online - SAP My Vatika](https://sapmyvatika.com/public/product/cinder-heavenly-vatika-lightweight-soil-additive-for-aeration-drainage)，煤渣，1 张。
- [Buy Washed cinder 2mm-8mm in Kolkata | from ₹25 | Mahika's Gardening Solutions — Mahika's Gardening Solutions](https://www.themgs.in/shop/product.php?id=467)，煤渣，1 张。
- [3/4" Red Cinder | Soil Plus](https://www.soilpluskona.com/products/3%2F4%22-red-cinder)，煤渣，1 张。
- [1.5" Red Cinder | Soil Plus](https://www.soilpluskona.com/products/1.5%22-red-cinder)，煤渣，1 张。
- [Washed Cinder for plants - cinder for roses , succulents](https://www.alkarty.com/Cinder-for-plants-khanger)，煤渣，1 张。
- [Black Cinder - Hilton Landscape Supply](https://hiltonlandscapesupply.com/product/black-cinder/)，煤渣，1 张。
- [Irish Moss Peat. World's best soil conditioner. | Shop Plants | Garden Seeds and Bulbs Online % %](https://www.seedsplantsbulbs.com/product/irish-moss-peat/)，泥炭，2 张。
- [Peat Moss - Super Peat Moss | Mourian Agro, Pollachi.](https://www.mourian.com/super-peat-moss)，泥炭，4 张。
- [Peat - PeatLand](https://peat.eu/peat/)，泥炭，4 张。
- [Baltic peat moss raw materials - Zelta Zeme](https://zeltazeme.com/raw-materials/)，泥炭，6 张。
- [Raw materials - Areapeat](https://areapeat.com/product-range/)，泥炭，4 张。
- [Peat - Klasmann-Deilmann](https://klasmann-deilmann.com/en/products-solutions/alternative-raw-materials/peat/)，泥炭，1 张。
- [There’s peat and peat: how white and black types differ - Klasmann-Deilmann](https://klasmann-deilmann.com/en/theres-peat-and-peat-how-white-and-black-types-differ/)，泥炭，1 张。
- [Peat Moss - Rah Nik Kesht](https://rahnikkesht.com/en/peat-moss/)，泥炭，1 张。

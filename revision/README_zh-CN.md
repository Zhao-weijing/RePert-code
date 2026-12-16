# RePert 修订版复现说明

两份数据 ZIP 是修订稿的独立投稿附件，代码仓库不含这两个压缩包。审稿时从期刊系统的补充材料下载，收到完整复现包时可直接用软件包旁边的两份 ZIP。取不到原件时，请联系通讯作者索取本次修订对应的版本。详见[附件说明](DATA_ACCESS.md)和[校验值](archives.json)。

解压软件包后，将原封不动的 Supplementary Data 1.zip 和 Supplementary Data 2.zip 放在 RePert-code 文件夹旁边。使用 Python 3.12，在 RePert-code 目录打开终端。以下命令适用于 Windows PowerShell。

    python -B revision/reproduce.py --check-data
    python -m venv ../repert-env
    ../repert-env/Scripts/python.exe -m pip install -r revision/requirements.txt
    ../repert-env/Scripts/python.exe -B revision/reproduce.py

结果写入软件目录同级的 replay。已有同名目录时，通过 --out 指定新目录，不会覆盖旧结果。通过 --data 可指定两份 ZIP 的存放目录。只做数值核查可加 --no-plots。仅核对软件文件完整性时运行 python -B revision/reproduce.py --verify-only，无需安装绘图依赖。

- report.json 记录数值核查和每张图的像素比对。字库和渲染环境不同时，图像可能不同。复现原布局需安装 Arial。
- logs 保存每一步的记录。analysis/Tables_S7-S16.tex 为重建的表格主体，表 1 和 S1–S6 的既有显示记录在 analysis/Additional_Data/Tables/printed。
- plots/output 下的 figure*.pdf 为主图和补图。图 1 直接沿用作者示意图，图 2、3 及 S1–S4 依赖原矢量图，图 4、5 和 S5、S6 由脚本绘制。图 5 的原始预测分支为 IMR 加残差，任务校准的 ReCA 结果另列。
- CPU 流程从数值记录和保存的预测验证论文结果。表 S14 的独立转导示例可另行拟合。表 S15 要重新推理需原始检查点，表 S16 要重新训练需下载原始计数等数据。详见 [训练说明](TRAINING.md) 和 [各图表的数据来源](README.md)。

请保留项目根目录的文件结构。第一条命令只检查软件和两份 ZIP，不解压数据。Markdown 文档单列清单，日常复现不受措辞调整影响，打包前仍须通过[严格检查](MAINTENANCE.md)。代码根目录的原始论文说明保留了初投稿时的命名，修订版以本目录为准。

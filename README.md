# motic质控
1. 修改download.sh中的taskid和存储位置save_path并运行
2. 用split_set.py划分数据集，需要修改其中的save_path以及对应的训练集、验证集、测试集文件位置名称（train_txt/valid_txt/test_txt）
3. 利用finetune.sh脚本文件进行训练模型，需要修改其中的data_file为设置的划分数据集名称
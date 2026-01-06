import csv
import os
import random

random.seed(1)

# label_dict = {'正常区域': 0, '异常检测结果': 0, '刀痕': 0, '刀痕(小)': 0, '刀痕(大)/裂隙':0,
#               '扫描模糊不清': 1, '模糊': 1,
#               '封片气泡': 2, 
#               '阴影': 3, '杂质或溢胶污染': 3, '组织污染': 3, '封片不全': 3, '污染/杂质': 3, 
#               '折页式折叠': 4, 
#               '褶皱': 5,
#               '分散裂隙': 6, '组织空窗': 6, '空窗/裂隙': 6}

# label_dict = {'正常区域': 0, '异常检测结果': 0, '扫描模糊不清': 0, '模糊': 0, '刀痕的裂隙': 0, '刀痕的负样本':0, '正常组织': '0-6',
#               '封片气泡': 1, 
#               '阴影': 2, '杂质或溢胶污染': 2, '组织污染': 2, '封片不全': 2, '污染/杂质': 2, 
#               '折页式折叠': 3, '褶皱': 3, '褶皱/折叠': 3,
#               '组织空窗': 4, '空窗/裂隙': 4, '空窗/空隙': 4,
#               '刀痕': 5, '刀痕(大)/裂隙':5, '刀痕/裂隙':5,
#               '分散裂隙典型区域': 6, '分散裂隙/颤痕': 6, '分散裂痕': 6,
#               '颤痕': 7,
#               '摊片气泡': 8,
#               '刀痕(小)': 9,}

# label_dict = {'正常区域': 0, '异常检测结果': 0, '扫描模糊不清': 0, '模糊': 0, '刀痕的裂隙': 0, '刀痕的负样本':0, '正常组织': '0-6',
#               '封片气泡': 1, 
#               '阴影': 2, '杂质或溢胶污染': 2, '组织污染': 2, '封片不全': 2, '污染/杂质': 2, 
#               '折页式折叠': 3, '褶皱': 3, '褶皱/折叠': 3,
#               '组织空窗': 4, '空窗/裂隙': 4, '空窗/空隙': 4,
#               '刀痕': 5, '刀痕(大)/裂隙':5, '刀痕/裂隙':5, '刀痕(小)': 5,
#               '摊片气泡': 6,}

label_dict = {'正常区域': 0, '异常检测结果': 0, '扫描模糊不清': 0, '模糊': 0, '刀痕的裂隙': 0, '刀痕的负样本':0, '正常组织': '0-6',
              '阴影': 1, '杂质或溢胶污染': 1, '组织污染': 1, '封片不全': 1, '污染/杂质': 1, '制片异常(污染)': 1,
              '折页式折叠': 2, '褶皱': 2, '褶皱/折叠': 2, '制片异常(褶皱)': 2,
              '组织空窗': 3, '空窗/裂隙': 3, '空窗/空隙': 3,
              '刀痕': 4, '刀痕(大)/裂隙':4, '刀痕/裂隙':4, '刀痕(小)': 4
            }


downloaded_patch_save_path = '/media/disk5/hch/project/qc_new_model/data'

train_txt = open('/media/disk5/hch/project/qc_new_model/train1.txt', 'w')
val_txt = open('/media/disk5/hch/project/qc_new_model/val1.txt', 'w')
test_txt = open('/media/disk5/hch/project/qc_new_model/test1.txt', 'w')

for d in os.listdir(downloaded_patch_save_path):
    d_path = os.path.join(downloaded_patch_save_path, d)
    for slide_id in os.listdir(d_path):
        slide_path = os.path.join(d_path, slide_id, 'Overview')
        for category in os.listdir(slide_path):
            if category == '分散裂隙':
                continue
            if category == '扫描异常':
                continue
            if category == '摊片气泡':
                continue
            if category == '封片气泡':
                continue
            if category == '污染':
                category = '污染/杂质'
            if category == '刀痕(大)':
                category = '刀痕(大)/裂隙'
            if category == '刀痕' and '裂隙' in os.listdir(os.path.join(slide_path, category)):
                category = '刀痕/裂隙'
            if category == '空窗' and '裂隙' in os.listdir(os.path.join(slide_path, category)):
                category = '空窗/裂隙'
            if category == '空窗' and '空隙' in os.listdir(os.path.join(slide_path, category)):
                category = '空窗/空隙'
            if category == '褶皱' and '折叠' in os.listdir(os.path.join(slide_path, category)):
                category = '褶皱/折叠'
            if category == '分散裂隙':
                category = '分散裂隙/颤痕'
            patch_path = os.path.join(slide_path, category, 'images')
            mask_path = os.path.join(slide_path, category, 'masks')
            patch_list = os.listdir(patch_path)

            random.shuffle(patch_list)
            train_list = patch_list[:int(len(patch_list) * 0.7)]
            val_list = patch_list[int(len(patch_list) * 0.7): int(len(patch_list) * 0.8)]
            test_list = patch_list[int(len(patch_list) * 0.8):]

            label = str(label_dict[category])
            
            for patch in train_list:
                train_txt.write(os.path.join(patch_path, patch) + ' ' + os.path.join(mask_path, patch) + ' ' + label + '\n')
            for patch in val_list:
                val_txt.write(os.path.join(patch_path, patch) + ' ' + os.path.join(mask_path, patch) + ' ' + label + '\n')
            for patch in test_list:
                test_txt.write(os.path.join(patch_path, patch) + ' ' + os.path.join(mask_path, patch) + ' ' + label + '\n')

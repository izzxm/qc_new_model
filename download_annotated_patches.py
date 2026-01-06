#!/usr/bin/env python
# -*- coding:utf-8 -*-
# date: 2020/6
# author:luowei wukun
# emai:luowei0701@buaa.edu.cn

import cv2
import os, datetime
import functools
import numpy as np
import time
from queue import Queue
import threading
import argparse
from config import *
from interface import *
from utils import *
from multiprocessing import Pool
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor


EXCLUDE_TYPES = ['分散裂隙/颤痕', '分散裂隙典型区域', '分散裂隙', '分散裂痕','颤痕','垃圾', '组织缺失', '模糊不清', '拼接错误', '评分结果', 'IHC',"摊片气泡",'封片气泡','扫描异常']
# EXCLUDE_TYPES = ['分散裂隙/颤痕', '分散裂隙典型区域', '分散裂隙', '垃圾', '组织缺失', '异常检测结果', '模糊', '模糊不清', '拼接错误', '扫描模糊不清', '评分结果', 'IHC']
# EXCLUDE_TYPES = ['异常检测结果']
# DOWNLOAD_TYPES = ['刀痕(大)/裂隙', '刀痕(小)', '正常区域']
# DOWNLOAD_TYPES = ['正常区域','异常检测结果','扫描模糊不清','模糊','刀痕的裂隙','刀痕的负样本','正常组织','阴影','杂质或溢胶污染','组织污染','封片不全','污染/杂质','折页式折叠','褶皱','褶皱/折叠','组织空窗','空窗/裂隙','空窗/空隙','刀痕','刀痕(大)/裂隙','刀痕/裂隙','刀痕(小)',]  # '制片异常(污染)','制片异常(褶皱)'
DOWNLOAD_TYPES = ['正常区域','异常检测结果','扫描模糊不清','模糊','刀痕的裂隙','刀痕的负样本','正常组织','阴影','杂质或溢胶污染','组织污染','封片不全','污染/杂质','折页式折叠','褶皱','褶皱/折叠','组织空窗','空窗/裂隙','空窗/空隙','刀痕','刀痕(大)/裂隙','刀痕/裂隙','刀痕(小)','制片异常(污染)','制片异常(褶皱)']  # 

def parse_args():
    parser = argparse.ArgumentParser(description="download medical data")
    parser.add_argument('--host', default="https://med.motic.com", type=str, required=False)
    parser.add_argument('--appId', default="1C5D20BE-FF9F-4DCD-A9B8-18D327E098C2", type=str, required=False)  # inspect3--5198534C-8AFC-4597-BA40-41EC5BEF6697  easytrain--1C5D20BE-FF9F-4DCD-A9B8-18D327E098C2
    parser.add_argument('--secretKey', default="FB26F8705FC99A0391405ABF2B69CFDA", type=str, required=False)  # BEF484F30D061332CC18D09CEC2B9E9A  FB26F8705FC99A0391405ABF2B69CFDA
    # parser.add_argument('--taskId', default="6B5CE093-B899-EE11-80E4-CACD822EE248", type=str, required=False) # V1.0测试_fold  # 正常
    # parser.add_argument('--taskId', default="B948C9DD-B899-EE11-80E4-CACD822EE248", type=str, required=False) # 摊片气泡_wk  ############ 这个不要
    # parser.add_argument('--taskId', default="9F906B00-B999-EE11-80E4-CACD822EE248", type=str, required=False) # 质控0919  # 正常
    # parser.add_argument('--taskId', default="5F535E1A-B999-EE11-80E4-CACD822EE248", type=str, required=False) # 质控0923  # 正常
    # parser.add_argument('--taskId', default="7EDAE49C-FE67-EE11-80E4-CACD822EE248", type=str, required=False) # 质控0919-副本  # 正常
    # parser.add_argument('--taskId', default="5760739F-0168-EE11-80E4-CACD822EE248", type=str, required=False) # 质控0923-副本  # 正常
    # parser.add_argument('--taskId', default="10A21FFF-0068-EE11-80E4-CACD822EE248", type=str, required=False) # 质控1009  # 正常
    # parser.add_argument('--taskId', default="CAB54513-7571-EE11-80E4-CACD822EE248", type=str, required=False) # 质控1016-副本  # 只剩一张了
    # parser.add_argument('--taskId', default="C789FFB7-978F-EE11-80E4-CACD822EE248", type=str, required=False) # 分散裂隙-颤痕  ############ 这个不要
    parser.add_argument('--taskId', default="13C43C85-519E-EE11-80E4-CACD822EE248", type=str, required=False) # 质控1218-副本  # 需要解冻
    # parser.add_argument('--taskId', default="0BBC9B85-C0BC-EE11-80E4-CACD822EE248", type=str, required=False) # 质控AI复核1
    # parser.add_argument('--taskId', default="4A5CB3B8-C0BC-EE11-80E4-CACD822EE248", type=str, required=False) # 质控AI复核2
    # parser.add_argument('--taskId', default="B91F36E2-77E0-F011-8148-B0FE5D4CC24D", type=str, required=False) # IHC2--B91F36E2-77E0-F011-8148-B0FE5D4CC24D  IHC_new--3E2E8E8E-ABDF-F011-8148-B0FE5D4CC24D
    parser.add_argument('--save_path', default="/media/disk5/hch/project/qc_new_model/data/HE", type=str, required=False)
    parser.add_argument('--PATCH_SIZE', default=1024, type=int, required=False,
                        help='patch_size')
    parser.add_argument('--MASK_SIZE', default=256, type=int, required=False,
                        help='patch_size')
    parser.add_argument('--EXPAND_FACTOR', default=2, type=float, required=False,
                        help='expanded_patch_size = patch_size * EXPAND_FACTOR')
    parser.add_argument('--imagetype', default="HE", type=str, required=False)
    args = parser.parse_args()
    return args


def log(func):
    @functools.wraps(func)
    def wraper(*args, **kw):
        nowtime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print("{}  {}".format(nowtime, func.__name__))
        return func(*args, **kw)

    return wraper


@log
def getPointXY(cordpath):
    with open(cordpath) as f:
        x_point = [int(line.strip().split(',')[1]) for line in f]
        f.seek(0)
        y_point = [int(line.strip().split(',')[2]) for line in f]

        print(x_point)
        print(y_point)

    return x_point, y_point


# @log
# def MG_SetHost(host):
#     default_host = moticSDK.MG_GetHost_func()  # @1
#     print("     default:", str(default_host, 'utf-8'))
#     host = bytes(host, 'utf-8')
#     moticSDK.MG_SetHost_func(host)  # @2
#     set_host = moticSDK.MG_GetHost_func()
#     print("     set:", str(set_host, 'utf-8'))
#     new_host = moticSDK.MG_GetHost_func()
#     print("     new:", str(new_host, 'utf-8'))


# @log
# def MG_SetCredential(appId, secretKey):
#     response = moticSDK.MG_SetCredential_func(appId, secretKey)  # no response
#     print("response from MG_SetCredential_func:{}".format(bool(response)))


@log
class MG_download():
    def __init__(self, taskId, SaveRoot):
        self.taskId = taskId
        self.SaveRoot = SaveRoot
        self.MAGNIFICATION_dict = {'Large': 40, 'Medium': 20, 'Small': 10, 'Overview': 5, 'Thumbnail': 1.25}

    def in_MG_GetTaskROI(self):
        roi, count = MG_GetTaskROI(self.taskId)
        print("response from MG_GetTaskROI_func:\ncounts of TaskROI:{}".format(count))
        assert (count > 0)
        return (roi, count)

    def TaskROIwithSlideId(self):
        ROI, ROIcount = self.in_MG_GetTaskROI()
        ROI_SlideId_dict = {}
        for i in range(ROIcount):
            ROI_SlideId_dict.setdefault(ROI[i].slideId, []).append(ROI[i])
        return ROI_SlideId_dict

    def in_MG_GetSlideMetadata(self, slideId):
        return MG_GetSlideMetadata(self.taskId, slideId)

    def in_MG_GetSlideLayer(self, obj, slideId):
        layer_data= MG_GetSlideLayer(self.taskId, slideId, obj)
        return layer_data[0], layer_data[1], layer_data[2]

    def in_GetTileImage(self, slideId, metadata, layerIndex, y, x):
        return GetTileImage(self.taskId, slideId, metadata.tileWidth, metadata.tileHeight, layerIndex, y, x, timeout=15)


    def CopytoImage(self, slideId, metadata, layerIndex, image_list, temp_image, scan_mask=None):
        while (not image_list.empty()):
            [y, x] = image_list.get()
            img_tile, height, width = self.in_GetTileImage(slideId, metadata, layerIndex, y, x)
            temp_image[y * metadata.tileHeight:y * metadata.tileHeight + height,
            x * metadata.tileWidth:x * metadata.tileWidth + width] = img_tile
            if scan_mask is not None:
                tile_rgb_var = np.var(img_tile, axis=(0, 1))
                if tile_rgb_var.all() == 0:
                    scan_mask[y * metadata.tileHeight:y * metadata.tileHeight + height,
                    x * metadata.tileWidth:x * metadata.tileWidth + width] = False
                else:
                    scan_mask[y * metadata.tileHeight:y * metadata.tileHeight + height,
                    x * metadata.tileWidth:x * metadata.tileWidth + width] = True

    def GetRawImage(self, slideId, MAGNIFICATION, DownloadScanMask=False):
        obj = self.MAGNIFICATION_dict.get(MAGNIFICATION)  ##可选择图片层级
        print(obj)
        metadata = self.in_MG_GetSlideMetadata(slideId)
        # print(metadata)
        layerIndex, rows, cols = self.in_MG_GetSlideLayer(obj, slideId)
        print("layerIndex:{}, rows:{}, cols:{}".format(layerIndex, rows, cols))
        temp_image = np.zeros(
            (int(metadata.imageHeight / 2 ** layerIndex), int(metadata.imageWidth / 2 ** layerIndex), 3),
            np.uint8)
        if DownloadScanMask:
            scan_mask = np.zeros(
                (int(metadata.imageHeight / 2 ** layerIndex), int(metadata.imageWidth / 2 ** layerIndex)),
                np.uint8)
        else:
            scan_mask = None
        image_list_all = []

        for z in range(NUM_THREAD):
            rows_start = z * rows // NUM_THREAD
            rows_end = (z + 1) * rows // NUM_THREAD
            image_list_queue = Queue()
            for y in range(rows_start, rows_end):
                for x in range(cols):
                    image_list_queue.put([y, x])
            image_list_all.append(image_list_queue)
        t_thread = []
        for i in range(NUM_THREAD):
            t = threading.Thread(target=self.CopytoImage,
                                 args=(slideId, metadata, layerIndex, image_list_all[i], temp_image, scan_mask))
            t.start()
            t_thread.append(t)
        for t in t_thread:
            t.join()

        if scan_mask is None:
            return temp_image, metadata
        else:
            return temp_image, scan_mask, metadata


    def GetThumbnail(self, slideId, MAGNIFICATION='Thumbnail'):
        print(slideId)
        if os.path.exists(os.path.join(self.SaveRoot, slideId+'Thumbnail.jpg')):
            print('Thumbnail of this Slide already exists. Skip.')
            return
        temp_image, metadata = self.GetRawImage(slideId, MAGNIFICATION)
        cv2.imwrite(os.path.join(self.SaveRoot, slideId+'Thumbnail.jpg'), temp_image[:,:,(2,1,0)])
        

    def GetOverview(self, slideId, MAGNIFICATION='Overview'):
        print(slideId)
        SlideRoot = os.path.join(self.SaveRoot, slideId)
        if not os.path.exists(SlideRoot):
            os.makedirs(SlideRoot)
        elif os.path.exists(os.path.join(SlideRoot, 'Overview.jpg') and os.path.join(SlideRoot, 'TissueMask.png')):
            print('Overview of this Slide already exists. Skip.')
            return
        else:
            pass
        temp_image, metadata = self.GetRawImage(slideId, MAGNIFICATION)
        temp_image = temp_image[:,:,(2,1,0)]
        cv2.imwrite(os.path.join(SlideRoot, 'Overview.jpg'), temp_image)
        
        if os.path.getsize(os.path.join(SlideRoot, 'Overview.jpg'))/ 1024**2 < 0.1:
            return True
        image_hsv = cv2.cvtColor(temp_image, cv2.COLOR_BGR2HSV)
        ret, tissueMask = cv2.threshold(image_hsv[:, :, 2], 210, 255, cv2.THRESH_BINARY_INV)
        structElementSize = 30
        element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * structElementSize + 1, 2 * structElementSize + 1))
        tissueMask = cv2.morphologyEx(tissueMask, cv2.MORPH_CLOSE, element)
        cv2.imwrite(os.path.join(SlideRoot, 'TissueMask.png'), tissueMask)
        return False

    def GetPatches(self, slideId, patch_size, MAGNIFICATION, PATCH_MEAN_THRESH_MAX, PATCH_MEAN_THRESH_MIN,
                   PATCH_SIZE_THRESH):
        print(slideId)
        PatchRoot = os.path.join(self.SaveRoot, slideId, MAGNIFICATION)
        InfoRoot = os.path.join(self.SaveRoot, slideId, MAGNIFICATION + '.txt')
        if not os.path.exists(PatchRoot):
            os.makedirs(PatchRoot)
        elif os.path.exists(InfoRoot):
            print('Patches of {} level already exist. Skip.'.format(MAGNIFICATION))
            return
        else:
            pass
        temp_image, metadata = self.GetRawImage(slideId, MAGNIFICATION)
        temp_image = temp_image[:,:,(2,1,0)]
        temp_height = temp_image.shape[0]
        temp_width = temp_image.shape[1]
        r = int(temp_height / patch_size)
        c = int(temp_width / patch_size)
        for y in range(r + 1):
            for x in range(c + 1):
                patch_image = temp_image[y * patch_size:min((y + 1) * patch_size, temp_height),
                              x * patch_size:min((x + 1) * patch_size, temp_width)]
                if y == r or x == c:
                    patch_image = np.pad(patch_image, (
                        (0, patch_size - patch_image.shape[0]), (0, patch_size - patch_image.shape[1]), (0, 0)),
                                         'constant',
                                         constant_values=(255,))
                mean = np.mean(patch_image)
                if mean > PATCH_MEAN_THRESH_MAX or mean < PATCH_MEAN_THRESH_MIN:
                    continue

                patch_name = os.path.join(PatchRoot, '{:04d}_{:04d}.jpg'.format(y, x))
                # patch_image = cv2.cvtColor(patch_image, cv2.COLOR_BGR2RGB) # EGFR Gastric not need
                cv2.imwrite(patch_name, patch_image)

                patch_size_temp = os.path.getsize(patch_name)
                patch_size_temp = patch_size_temp / float(1024)
                if patch_size_temp < PATCH_SIZE_THRESH:
                    os.remove(patch_name)

        
        with open(InfoRoot, 'w') as f:
            f.write('slideId: ' + slideId + '\nObjective: ' + str(
                self.MAGNIFICATION_dict.get(MAGNIFICATION)) + '\nCalibration: ' + str(
                metadata.calibration) + '\nPatch_size: ' + str(patch_size) +
                    '\nrows: ' + str(r + 1) + '\ncols: ' + str(c + 1) + '\nheight: ' + str(
                temp_height) + '\nwidth: ' + str(temp_width))
    
    def GetOverviewAndMask(self, slideId, MAGNIFICATION='Overview'):
        SlideRoot = os.path.join(self.SaveRoot, slideId)
        if not os.path.exists(SlideRoot):
            os.makedirs(SlideRoot)
        elif os.path.exists(os.path.join(SlideRoot, 'NormOverview.jpg')):
            print('Normalized Overview of this Slide already exists. Skip.')
            return
        else:
            pass

        anno_mask_dict = GetAnnoMask(self.taskId, slideId, MAGNIFICATION, EXCLUDE_TYPES, DOWNLOAD_TYPES)
        for anno_name in anno_mask_dict.keys():
            anno_mask = anno_mask_dict[anno_name]
            cv2.imwrite(os.path.join(SlideRoot, '{}.png'.format(anno_name.replace('/', '-'))), anno_mask)

        overview_image_raw, overview_scan_mask, metadata = self.GetRawImage(slideId, MAGNIFICATION, DownloadScanMask=True)
    
        overview_scan_mask = cv2.dilate(np.asarray(overview_scan_mask, np.uint8)*255, np.ones((5,5)))
        overview_scan_mask = cv2.erode(overview_scan_mask, np.ones((30,30))) > 0

        overview_image_bcd, overview_image_hsv_o = bcd(overview_image_raw, overview_scan_mask)
        overview_tissue_mask = np.asarray(overview_image_hsv_o[:, :, 1] > 15, np.uint8) * 255
        overview_tissue_mask[~overview_scan_mask] = 0
        
        normalizer = StainNormalizer()
        overview_image, normed_od = normalizer.he_decomp_and_norm(overview_image_bcd, overview_tissue_mask>128)
        overview_image = overview_image[:,:,(2,1,0)]
        cv2.imwrite(os.path.join(SlideRoot, 'NormOverview.png'), overview_image)


    def GetOverviewAndMask_IHC(self, slideId, MAGNIFICATION='Overview'):
        SlideRoot = os.path.join(self.SaveRoot, slideId)
        if not os.path.exists(SlideRoot):
            os.makedirs(SlideRoot)
        elif os.path.exists(os.path.join(SlideRoot, 'NormOverview.jpg')):
            print('Normalized Overview of this Slide already exists. Skip.')
            return
        else:
            pass

        # anno_mask_dict = GetAnnoMask(self.taskId, slideId, MAGNIFICATION, EXCLUDE_TYPES, DOWNLOAD_TYPES)
        # for anno_name in anno_mask_dict.keys():
        #     anno_mask = anno_mask_dict[anno_name]
        #     cv2.imwrite(os.path.join(SlideRoot, '{}.png'.format(anno_name.replace('/', '-'))), anno_mask)

        overview_image_raw, overview_scan_mask, metadata = self.GetRawImage(slideId, MAGNIFICATION, DownloadScanMask=True)
    
        overview_scan_mask = cv2.dilate(np.asarray(overview_scan_mask, np.uint8)*255, np.ones((5,5)))
        overview_scan_mask = cv2.erode(overview_scan_mask, np.ones((30,30))) > 0

        overview_image_bcd, overview_image_hsv_o = bcd_ihc(overview_image_raw, overview_scan_mask)
        overview_tissue_mask = np.asarray(overview_image_hsv_o[:, :, 1] > 3, np.uint8) * 255
        overview_tissue_mask[~overview_scan_mask] = 0
        
        ## sam start
        height, width = overview_image_raw.shape[:2]
        new_width = width // 10
        new_height = height // 10
        overview_image_resize = cv2.resize(overview_image_raw, (new_width, new_height), interpolation=cv2.INTER_AREA)
        mask_temp = np.copy(overview_tissue_mask)

        # unique_vals, counts = np.unique(mask_temp, return_counts=True)  # overview_tissue_mask 里面只有 0 和 255 像素值
        # for v, c in zip(unique_vals, counts):
        #     print(f"值 {v}: {c} 个像素")

        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (49, 49))
        kernel_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

        closed  = cv2.morphologyEx(mask_temp, cv2.MORPH_CLOSE, kernel_close)
        # cv2.imwrite(f'{overview_savepath}/overview_tissue_mask_close.png', closed.astype(np.uint8))
        processed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)
        # cv2.imwrite(f'{overview_savepath}/overview_tissue_mask_open.png', processed.astype(np.uint8))

        overview_tissue_mask_resize = cv2.resize(processed, (new_width, new_height), interpolation=cv2.INTER_AREA)

        foreground = overview_tissue_mask_resize > 128

        mask_area_ = foreground.shape[0] * foreground.shape[1]

        contours, _ = cv2.findContours(foreground.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        # Calculate the center points of the contours
        point_coords = []
        point_labels = []
        # print(f"有 {len(contours)} 个轮廓")
        for contour in contours:
            area_ = cv2.contourArea(contour)
            area_radio = area_ / mask_area_
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])

                # get RGB tuple (cast to int)
                # pixel = overview_image_resize[cY, cX]
                # rgb_tuple = (int(pixel[0]), int(pixel[1]), int(pixel[2]))

                point_coords.append([cX, cY])
                per = 0.05
                if (
                    cX < per * overview_tissue_mask_resize.shape[1]
                    or cX > (1-per) * overview_tissue_mask_resize.shape[1]
                    or cY < per * overview_tissue_mask_resize.shape[0]
                    or cY > (1-per) * overview_tissue_mask_resize.shape[0]
                or area_radio < 0.005):
                    point_labels.append(0)  #  Background point
                else:
                    point_labels.append(1)  #  Foreground point
                
            else:
                continue

        # Convert to numpy arrays
        point_coords = np.array(point_coords)
        point_labels = np.array(point_labels)

        ## create sam predictor
        model_type = "vit_t"
        sam_checkpoint = "./mobile_sam/mobile_sam.pt"
        device = "cuda:2" if torch.cuda.is_available() else "cpu"
        mobile_sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        mobile_sam.to(device=device)
        mobile_sam.eval()
        predictor = SamPredictor(mobile_sam)
        predictor.set_image(overview_image_resize)
        masks, iou_predictions, _ = predictor.predict(point_coords=point_coords, point_labels=point_labels, multimask_output=True)
        print('iou_predictions:', iou_predictions)
        best_mask_index = np.argmax(iou_predictions)
        # if iou_predictions[0][best_mask_index] < 0.93:
        #     print("iou_predictions[best_mask_index]:",iou_predictions[0][best_mask_index])
        #     best_mask_index = 1
        combined_mask = (masks[0][best_mask_index] * 255).astype(np.uint8)
        # combined_mask = np.zeros_like(overview_tissue_mask_resize, dtype=np.uint8)
        # for c, mask in enumerate(masks[0]):
        #     mask_array_ = (mask * 255).astype(np.uint8)
        #     cv2.imwrite(f'{overview_savepath}/mask_array_{c}.jpg', mask_array_)
        # cv2.imwrite(f'{overview_savepath}/combined_mask.jpg', combined_mask)
        combined_mask = cv2.resize(combined_mask, (width, height), interpolation=cv2.INTER_AREA)
        overview_tissue_mask = cv2.bitwise_and(overview_tissue_mask, combined_mask)
        # cv2.imwrite('/media/diskc/qc/results/overview_tissue_mask.jpg', overview_tissue_mask)
        # overview_tissue_mask_blur = overview_tissue_mask 

        # sam end


        kernel_close2 = cv2.getStructuringElement(cv2.MORPH_RECT, (71, 71))
        overview_tissue_mask = cv2.morphologyEx(overview_tissue_mask, cv2.MORPH_CLOSE, kernel_close2)
        return overview_tissue_mask


    def GetAnnotatedPatches(self, slideId, patch_size, mask_size, MAGNIFICATION, EXPAND_FACTOR, imagetype='HE', color_matcher=None):  
        print(slideId)
        PatchRoot = os.path.join(self.SaveRoot, slideId, MAGNIFICATION)  # 这个 self.SaveRoot 就是保存路径
        InfoRoot = os.path.join(self.SaveRoot, slideId, MAGNIFICATION + '.txt')
        if not os.path.exists(PatchRoot):
            os.makedirs(PatchRoot)
        elif os.path.exists(InfoRoot):
            print('Patches of {} level already exist. Skip.'.format(MAGNIFICATION))
            return
        else:
            pass

        temp_image, metadata = self.GetRawImage(slideId, MAGNIFICATION)
        if imagetype == 'IHC':
            overview_tissue_mask_IHC = self.GetOverviewAndMask_IHC(slideId, MAGNIFICATION)
        # print(temp_image.shape)
        temp_image = temp_image[:,:,(2,1,0)]
        temp_height = temp_image.shape[0]
        temp_width = temp_image.shape[1]

        anno_coord_dict = GetAnnoPatchesCoord(self.taskId, slideId, MAGNIFICATION, EXCLUDE_TYPES, DOWNLOAD_TYPES)
        # print(anno_coord_dict)

        for anno_name in anno_coord_dict.keys():
            AnnotatedPatchRoot = os.path.join(self.SaveRoot, slideId, MAGNIFICATION, anno_name)
            if not os.path.exists(AnnotatedPatchRoot):
                os.makedirs(AnnotatedPatchRoot)
            
            for coord, mask in anno_coord_dict[anno_name]:
                x, y, w, h = coord
                c_x = x + w // 2
                c_y = y + h // 2
                l_half = max(int(w / 2 * EXPAND_FACTOR), int(h / 2 * EXPAND_FACTOR))
                
                patch_image = np.zeros((l_half * 2, l_half * 2, 3), np.uint8)

                x_0 = max(0, c_x - l_half)
                x_1 = min(temp_width, c_x + l_half)
                y_0 = max(0, c_y - l_half)
                y_1 = min(temp_height, c_y + l_half)
                
                patch_image = temp_image[y_0: y_1, x_0: x_1]
                patch_image = np.pad(
                    patch_image, ((l_half - (c_x - x_0), l_half - (x_1 - c_x)), 
                        (l_half - (c_y - y_0), l_half - (y_1 - c_y)), (0, 0)), 'constant',constant_values=(255,)
                )
                patch_image = cv2.resize(patch_image, (patch_size, patch_size))


                patch_mask_for_color = None
                if imagetype == 'IHC':
                    patch_mask_for_color = overview_tissue_mask_IHC[y_0: y_1, x_0: x_1]
                    patch_mask_for_color = np.pad(
                        patch_mask_for_color,
                        ((l_half - (c_x - x_0), l_half - (x_1 - c_x)), 
                        (l_half - (c_y - y_0), l_half - (y_1 - c_y))),
                        'constant', constant_values=(0,)
                    )
                    # resize 时用最近邻，避免 mask 被插值成灰度
                    patch_mask_for_color = cv2.resize(
                        patch_mask_for_color,
                        (patch_size, patch_size),
                        interpolation=cv2.INTER_NEAREST
                    )
                    patch_mask_for_color = (patch_mask_for_color > 0)  # 转成 bool

                if imagetype == 'IHC' and patch_mask_for_color is not None:
                    patch_image = color_matcher.transform(
                        patch_image,
                        ihc_mask=patch_mask_for_color,   # bool mask，True 的位置才会变色
                        keep_background=True             # 背景保持原样
                    )

                
                ImageRoot = os.path.join(AnnotatedPatchRoot, 'images')
                if not os.path.exists(ImageRoot):
                    os.makedirs(ImageRoot)
                patch_name = os.path.join(ImageRoot, '{}_{}.png'.format(y_0, x_0))
                cv2.imwrite(patch_name, patch_image)

                mask = mask[y_0: y_1, x_0: x_1]
                mask = np.pad(
                    mask, ((l_half - (c_x - x_0), l_half - (x_1 - c_x)), 
                        (l_half - (c_y - y_0), l_half - (y_1 - c_y))), 'constant',constant_values=(0,)
                )
                mask = cv2.resize(mask, (mask_size, mask_size))
                MaskRoot = os.path.join(AnnotatedPatchRoot, 'masks')
                if not os.path.exists(MaskRoot):
                    os.makedirs(MaskRoot)
                mask_name = os.path.join(MaskRoot, '{}_{}.png'.format(y_0, x_0))
                cv2.imwrite(mask_name, mask)

        with open(InfoRoot, 'w') as f:
            f.write('slideId: ' + slideId + '\nObjective: ' + str(
                self.MAGNIFICATION_dict.get(MAGNIFICATION)) + '\nCalibration: ' + str(
                metadata.calibration) + '\nheight: ' + str(temp_height) + '\nwidth: ' + str(temp_width))

    def in_GetAnnotation(self, slideId, MAGNIFICATION, label_dict):
        print(slideId)
        obj = self.MAGNIFICATION_dict.get(MAGNIFICATION)
        layerIndex = self.in_MG_GetSlideLayer(obj, slideId)[0]
        metadata = self.in_MG_GetSlideMetadata(slideId)
        SlideRoot = os.path.join(self.SaveRoot, slideId)
        if not os.path.exists(SlideRoot):
            os.makedirs(SlideRoot)
        elif os.path.exists(
                os.path.join(SlideRoot, 'AnnotationMask.png') and os.path.join(SlideRoot, 'AnnotationDisplay.png')):
            print('AnnotationMask and AnnotationDisplay of this Slide already exist. Skip.')
            return
        else:
            pass
        temp_mask, temp_display = GetAnnotation(self.taskId, slideId, label_dict, MAGNIFICATION)
        cv2.imwrite(os.path.join(SlideRoot, 'AnnotationMask.png'), temp_mask)
        cv2.imwrite(os.path.join(SlideRoot, 'AnnotationDisplay.png'), temp_display)


@log
def main(args):
    Path = args.save_path
    taskId = args.taskId

    downloader = MG_download(taskId, Path)
    start = time.perf_counter()
    colortransfer = ODHistogramColorMatcher() 
    exclude_list = [
        # '063AEA0A-1967-49A4-9A28-250E688F0270',
        # 'B50D6329-C35F-4346-AD64-24C1B732C85D',
        # '7E8D5775-B41F-434B-97D1-DA928AD3485F',
        # 'A363443C-285E-4DE6-B9DC-DB3499490DEC',
        # 'E3D06EB3-1253-42DC-A4EC-8DAB613D585D',
        # 'CAD808D7-F9F9-4CD7-BC5C-35049C4889A9',
        # '1EBEA204-3A36-4FFE-98BF-D87C7AA5E7CA'
    ]
    for i, slideId in enumerate(downloader.TaskROIwithSlideId()):
        print("\n-------------------", i + 1, "---------------------")
        if slideId not in exclude_list: 
            # downloader.GetOverviewAndMask(slideId)
            downloader.GetAnnotatedPatches(slideId, args.PATCH_SIZE, args.MASK_SIZE, 'Overview', args.EXPAND_FACTOR, imagetype=args.imagetype, color_matcher=colortransfer)
            # try:
            #     downloader.GetAnnotatedPatches(slideId, args.PATCH_SIZE, 'Overview', args.EXPAND_FACTOR)
            # except:
            #     with open('./failed_slideId.txt', 'a') as f:
            #         nowtime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            #         f.write("{} :{}".format(nowtime, slideId))

    print('\nThe total number of Slides :', i + 1)
    elapsed = (time.perf_counter() - start)
    print('Time used of data download:{}\n'.format(elapsed))
    print('============================================\n')


if __name__ == "__main__":
    args = parse_args()
    print(args)

    MG_SetHost(args.host)
    MG_SetApp(args.appId, args.secretKey)

    main(args)
    # try:
    #     main(args)
    # except Exception as e:
    #     with open('./except.txt', 'a') as f:
    #         nowtime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    #         f.write("{} :{}\n".format(nowtime, repr(e)))




# export LD_LIBRARY_PATH=/media/disk2/hudingyi/data_download/mgapi_download_python-master/motic_sdk_lib:$LD_LIBRARY_PATH
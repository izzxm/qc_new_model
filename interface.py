#!/usr/bin/env python
# -*- coding:utf-8 -*-
# date: 2020/8
# author:luowei
# emai:luowei0701@buaa.edu.cn
import ctypes

import cv2
import shutil
# import motic_sdk_lib.MGCore as moticSDK
import motic_sdk_new.MGCore as moticSDK
import numpy as np
from queue import Queue
import threading
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_fixed

UPLOAD_RETRY_ATTEMPT_TIME = 3
UPLOAD_RETRY_WAIT_DURATION = 10

dangorous_taskids = (
    ## 芜湖胃癌
    '59917DFB-7A9D-E911-80CA-AA57E72A2A6F',  # 胃癌标注
    'BD72CE86-9D11-EA11-80D2-D41763AF8ABF',  # 胃癌质控
    'FBEA5F94-A2B6-E911-80CD-C741DFC88C76',  # 徐曼
    'B92FCCF5-26B4-E911-80CD-C741DFC88C76',  # 朱燕燕
    'A311C823-A3B6-E911-80CD-C741DFC88C76',  # 蒋艳
    '68F6F792-1BAE-E911-80CD-C741DFC88C76',  # 曹明

    ## 会诊平台宫颈癌数据
    '18872BDD-F992-E911-80CA-AA57E72A2A6F'  # 鳞癌
    '754183E6-2093-E911-80CA-AA57E72A2A6F'  # 腺癌

    ## 万康源子宫内膜癌
    '1DEC423E-F36B-1410-8D44-00FFFFFFFFFF',  # 标注数据汇总集合
    'D7EC423E-F36B-1410-8D44-00FFFFFFFFFF',  # 郑杰
)

scales = ['Large', 'Medium', 'Small', 'Overview', 'Minimum', 'Thumbnail']

MAGNIFICATION_dict = {
    'Large': 40,
    'Medium': 20,
    'Small': 10,
    'Overview': 5,
    'Minimum': 2.5,
    'Thumbnail': 1.25
}

secretKey_list = {
    '48CCCE03-70AA-E811-8103-AE6959A9C117': '5DDCC7561A636894691F0C33EBE048A0',  # Motic esaytrain
    '75D1C6A8-D10E-4EED-A225-22776AC40301': '42FA0D66044E6960E1420065A2DDEB03',  # Banlan esaytrain
    '4DC25DDC-2261-E711-AFA7-005056B50E11': '1FA10758C1BA28F2B66D2718939AB58E',  # Beihang AI
    '1C5D20BE-FF9F-4DCD-A9B8-18D327E098C2': 'FB26F8705FC99A0391405ABF2B69CFDA',  # Easytrain - Train_BUAA
}


def MG_SetHost(host):
    return moticSDK.MG_SetHost(host)


def MG_SetApp(appId, key=None):
    if key is None:
        ret = moticSDK.MG_SetCredential(appId, secretKey_list[appId])
    else:
        ret = moticSDK.MG_SetCredential(appId, key)
    return ret


def MG_Centre_registration(centre_name):
    if centre_name == 'MOTIC':
        appId = '48CCCE03-70AA-E811-8103-AE6959A9C117'
        host = 'https://med.motic.com/MotiCloud'

    elif centre_name == 'BANLAN':
        appId = '75D1C6A8-D10E-4EED-A225-22776AC40301'
        host = 'http://60.29.25.130:10080/MotiCloud/'

    # TODO add the information for remex lab server
    elif centre_name == 'REMEX_LAN_EASY_TRAIN':
        appId = '48CCCE03-70AA-E811-8103-AE6959A9C117'
        host = 'http://172.17.135.132:8080/MotiCloud/'

    elif centre_name == 'REMEX_LAN_AI':
        host = 'http://172.17.135.132:8080/MotiCloud/'

    elif centre_name == 'REMEX_WAN':
        appId = ''
        host = ''

    elif centre_name == 'LOCAL':
        host = ''

    else:
        NotImplementedError('The centre is not supported yet.')

    response = True
    if centre_name != 'LOCAL':
        if centre_name != 'MOTIC':
            MG_SetHost(host)
        response = MG_SetApp(appId)

    return response


def MG_TileCacheHome(CachePath):
    return moticSDK.MG_SetSlideTileCacheHome(CachePath)


def MG_RemoveCacheHome(CachePath):
    try:
        shutil.rmtree(CachePath)
        return True
    except Exception as e:
        print(e)
        return False


def MG_SetTaskMainProgress(taskId, percent, desc):
    return moticSDK.MG_SetTaskMainProgress(taskId, percent, desc[0], desc[1])


def MG_SetTaskStatus(taskId, status):
    if status == 0:
        return moticSDK.MG_SetTaskStatus(
            taskId, moticSDK.MG_TaskStatus_STARTED)
    if status == 1:
        return moticSDK.MG_SetTaskStatus(
            taskId, moticSDK.MG_TaskStatus_PROCESSING)
    if status == 2:
        return moticSDK.MG_SetTaskStatus(
            taskId, moticSDK.MG_TaskStatus_ABORTED)
    if status == 3:
        return moticSDK.MG_SetTaskStatus(
            taskId, moticSDK.MG_TaskStatus_FINISHED)


def MG_SetTaskSubProgress(taskId, percent):
    return moticSDK.MG_SetTaskSubProgress(taskId, percent)


def MG_GetSlideMetadata(taskId, slideId):
    metadata = moticSDK.MG_GetSlideMetadata(taskId, slideId)
    # print("GetSlideMetadata: ", response)
    if not metadata:
        return
    return metadata


def MG_GetTaskROI(taskId):
    roi = moticSDK.MG_GetTaskROI(taskId)
    # print (response,count.value)
    assert (roi and len(roi) > 0)
    return roi, len(roi)


def MG_GetSlideLayer(taskId, slideId, obj):
    [response, layerIndex, rows, cols] = moticSDK.MG_GetSlideLayer(taskId, slideId, obj)
    # print("GetSlideLayer: ", response)
    if not response:
        return
    return (layerIndex, rows, cols)


def GetTileImage(taskId, slideId, tileWidth, tileHeight, layerIndex, y, x, timeout=15):
    buf_size = tileWidth * tileHeight * 3 * 2
    buf = bytearray(buf_size)
    bsize, width, height = moticSDK.MG_GetSlideTile(
        taskId, slideId, layerIndex, y, x, moticSDK.MG_ImageFormat_RGB24, buf, timeout
    )

    if bsize:
        # print ('y={},x={},w={},h={},bsize:{}'.format(y,x,width,height,bsize))
        img_tile = np.frombuffer(buf, dtype=np.uint8)[:width * height * 3].reshape(
            height, width, 3)
    else:
        img_tile = 255 * np.ones((tileHeight, tileWidth, 3), np.uint8)
        width = tileWidth
        height = tileHeight
        print('cannot get y={},x={},w={},h={}. Use white images instead.'.format(y, x, width, height))

    return img_tile, height, width


def GetPatchImage(taskId, slideId, MAGNIFICATION, y, x, height, width):
    obj = MAGNIFICATION_dict.get(MAGNIFICATION)  ##可选择图片层级
    metadata = MG_GetSlideMetadata(taskId, slideId)
    layerIndex = MG_GetSlideLayer(taskId, slideId, obj)

    tileWidth = metadata.tileWidth
    tileHeight = metadata.tileHeight
    x_start_tile = x // tileWidth
    y_start_tile = y // tileHeight
    x_end_tile = min((x + width) // tileWidth, layerIndex[2] - 1)
    y_end_tile = min((y + height) // tileHeight, layerIndex[1] - 1)

    tmp_image = np.zeros(
        ((y_end_tile - y_start_tile + 1) * tileHeight, (x_end_tile - x_start_tile + 1) * tileWidth, 3), np.uint8
    )

    for y_id, row in enumerate(range(y_start_tile, y_end_tile + 1)):
        for x_id, col in enumerate(range(x_start_tile, x_end_tile + 1)):
            tile_image, height_, width_ = GetTileImage(taskId, slideId, tileWidth, tileHeight, layerIndex[0], row, col)
            tile_image = np.pad(
                tile_image, ((0, tileHeight - height_), (0, tileWidth - width_), (0, 0)), 'constant',
                constant_values=(255,)
            )
            tmp_image[(y_id * tileHeight):(y_id + 1) * tileHeight, (x_id * tileWidth):(x_id + 1) * tileWidth,
            :] = tile_image
    x_off = x % tileWidth
    y_off = y % tileHeight
    output = tmp_image[y_off:y_off + height, x_off:x_off + width]
    return output


def CopytoImage(taskId, slideId, tileWidth, tileHeight, layerIndex, image_list, temp_image):
    while (not image_list.empty()):
        [y, x] = image_list.get()
        img_tile, height, width = GetTileImage(taskId, slideId, tileWidth, tileHeight,
                                               layerIndex, y, x)
        temp_image[y * tileHeight:y * tileHeight + height,
        x * tileWidth:x * tileWidth + width] = img_tile


def GetRawImage(taskId, slideId, MAGNIFICATION, num_thread=8):
    obj = MAGNIFICATION_dict.get(MAGNIFICATION)  ##可选择图片层级
    metadata = MG_GetSlideMetadata(taskId, slideId)
    layerIndex, rows, cols = MG_GetSlideLayer(taskId, slideId, obj)
    print("layerIndex:", layerIndex, "rows:", rows, "cols:", cols)
    temp_image = np.zeros((int(metadata.imageHeight / 2 ** layerIndex),
                           int(metadata.imageWidth / 2 ** layerIndex), 3),
                          np.uint8)
    image_list_all = []
    for z in range(num_thread):
        rows_start = z * rows // num_thread
        rows_end = (z + 1) * rows // num_thread
        image_list_queue = Queue()
        for y in range(rows_start, rows_end):
            for x in range(cols):
                image_list_queue.put([y, x])
        image_list_all.append(image_list_queue)
    t_thread = []
    for i in range(num_thread):
        t = threading.Thread(target=CopytoImage,
                             args=(
                                 taskId,
                                 slideId,
                                 metadata.tileWidth,
                                 metadata.tileHeight,
                                 layerIndex,
                                 image_list_all[i],
                                 temp_image,
                             ))
        t.start()
        t_thread.append(t)
    for _, t in enumerate(tqdm(t_thread, ascii=True)):
        t.join()
    return temp_image


def GetTissueMask(temp_image):
    image_hsv = cv2.cvtColor(temp_image, cv2.COLOR_RGB2HSV)
    ret, tissueMask = cv2.threshold(image_hsv[:, :, 2], 210, 255,
                                    cv2.THRESH_BINARY_INV)
    tissueMask[image_hsv[:, :, 1] < 10] = 0
    structElementSize = 30
    element = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * structElementSize + 1, 2 * structElementSize + 1))
    tissueMask = cv2.morphologyEx(tissueMask, cv2.MORPH_CLOSE, element)
    return tissueMask


# TODO pointCount未找到
def GetAnnotation(taskId, slideId, label_dict, MAGNIFICATION):
    obj = MAGNIFICATION_dict.get(MAGNIFICATION)  ##可选择图片层级
    layerIndex = MG_GetSlideLayer(taskId, slideId, obj)[0]
    metadata = MG_GetSlideMetadata(taskId, slideId)
    temp_mask = np.zeros((int(metadata.imageHeight / 2 ** layerIndex),
                          int(metadata.imageWidth / 2 ** layerIndex)),
                         np.uint8)
    temp_display = np.zeros(
        (int(metadata.imageHeight / 2 ** layerIndex),
         int(metadata.imageWidth / 2 ** layerIndex), 3), np.uint8)

    ROI, ROIcount = MG_GetTaskROI(taskId)
    ROI_SlideId_dict = {}
    for i in range(ROIcount):
        ROI_SlideId_dict.setdefault(ROI[i].slideId, []).append(ROI[i])

    pts_all = []
    flag_class_list = []
    flag_correct = 0
    for Roi in ROI_SlideId_dict.get(slideId):
        anno = moticSDK.MG_GetSlideAnnotation(
            taskId, Roi)
        anno_count = len(anno)
        # print(response)
        for i in range(anno_count):
            if anno[i].type == moticSDK.MG_SlideAnnotationType_CURVECLOSED:
                # print(anno[i].name)
                if anno[i].name in label_dict:
                    flag_class_list.append(label_dict.get(anno[i].name)[1])
                    pts = []
                    for j in range(len(anno[i].pointX)):
                        pts.append([
                            int(anno[i].pointX[j] / 2 ** layerIndex),
                            int(anno[i].pointY[j] / 2 ** layerIndex)
                        ])
                    # print(label_dict.get(anno[i].name)[0])
                    cv2.fillPoly(temp_mask, np.array([pts]),
                                 label_dict.get(anno[i].name)[1])
                    random = np.random.RandomState(
                        label_dict.get(anno[i].name)[1])
                    color = random.uniform(0, 255, size=3).astype(int)
                    color = tuple([int(x) for x in color])
                    cv2.fillPoly(temp_display, np.array([pts]), color)
                elif anno[i].name == '-':
                    pts_ = []
                    for j in range(len(anno[i].pointX)):
                        pts_.append([
                            int(anno[i].pointX[j] / 2 ** layerIndex),
                            int(anno[i].pointY[j] / 2 ** layerIndex)
                        ])
                    pts_all.append(pts_)
                else:
                    flag_correct = 1
                    print('WARNING!!! This Annotation is Not marked correctly')


    if pts_all:
        if len(set(flag_class_list)) == 1:
            random = np.random.RandomState(flag_class_list[0])
            color = random.uniform(0, 255, size=3).astype(int)
            color = tuple([int(x) for x in color])
            for pts_alls in pts_all:
                cv2.fillPoly(temp_mask, np.array([pts_alls]),
                             flag_class_list[0])
                cv2.fillPoly(temp_display, np.array([pts_alls]), color)
        else:
            flag_correct = 1
            print("WARNING!!! This Slide has Unmarked Annotation")
    return temp_mask, temp_display

def GetAnnoPatchesCoord(taskId, slideId, MAGNIFICATION, EXCLUDE_TYPES=None, DOWNLOAD_TYPES=None):
    obj = MAGNIFICATION_dict.get(MAGNIFICATION)  ##可选择图片层级
    layerIndex = MG_GetSlideLayer(taskId, slideId, obj)[0]
    metadata = MG_GetSlideMetadata(taskId, slideId)

    ROI, ROIcount = MG_GetTaskROI(taskId)
    ROI_SlideId_dict = {}
    for i in range(ROIcount):
        ROI_SlideId_dict.setdefault(ROI[i].slideId, []).append(ROI[i])
    
    anno_coord_dict = {}
    for Roi in ROI_SlideId_dict.get(slideId):
        anno = moticSDK.MG_GetSlideAnnotation(
            taskId, Roi)
        anno_count = len(anno)
        # print(response)
        for i in range(anno_count):
            if anno[i].name in EXCLUDE_TYPES:
                continue
            if DOWNLOAD_TYPES and anno[i].name not in DOWNLOAD_TYPES:
                continue
            if anno[i].type == moticSDK.MG_SlideAnnotationType_CURVECLOSED:
                # print(anno[i].name)
                if anno[i].name not in anno_coord_dict.keys():
                    anno_coord_dict[anno[i].name] = []
                    
                temp_mask = np.zeros((int(metadata.imageHeight / 2 ** layerIndex),
                                        int(metadata.imageWidth / 2 ** layerIndex)),
                                        np.uint8)
                pts = []
                for j in range(len(anno[i].pointX)):
                    pts.append([
                        int(anno[i].pointX[j] / 2 ** layerIndex),
                        int(anno[i].pointY[j] / 2 ** layerIndex)
                    ])
                cv2.fillPoly(temp_mask, np.array([pts]), 255)
                coord = cv2.boundingRect(np.array(pts))
                # print(coord)
                anno_coord_dict[anno[i].name].append((coord, temp_mask))
            elif anno[i].type == moticSDK.MG_SlideAnnotationType_LINE:
                if anno[i].name not in anno_coord_dict.keys():
                    anno_coord_dict[anno[i].name] = []

                coord = int(anno[i].regionX  / 2 ** layerIndex), int(anno[i].regionY  / 2 ** layerIndex), \
                            int(anno[i].regionWidth / 2 ** layerIndex), int(anno[i].regionHeight / 2 ** layerIndex)

                temp_mask = np.zeros((int(metadata.imageHeight / 2 ** layerIndex),
                                        int(metadata.imageWidth / 2 ** layerIndex)),
                                        np.uint8)
                cv2.line(temp_mask, (coord[0], coord[1]), (coord[0] + coord[2], coord[1] + coord[3]), 255, 10)
                anno_coord_dict[anno[i].name].append((coord, temp_mask))
            elif anno[i].type == moticSDK.MG_SlideAnnotationType_RECTANGLE:
                if anno[i].name not in anno_coord_dict.keys():
                    anno_coord_dict[anno[i].name] = []

                coord = int(anno[i].regionX  / 2 ** layerIndex), int(anno[i].regionY  / 2 ** layerIndex), \
                            int(anno[i].regionWidth / 2 ** layerIndex), int(anno[i].regionHeight / 2 ** layerIndex)

                temp_mask = np.zeros((int(metadata.imageHeight / 2 ** layerIndex),
                                        int(metadata.imageWidth / 2 ** layerIndex)),
                                        np.uint8)
                cv2.rectangle(temp_mask, (coord[0], coord[1]), (coord[0] + coord[2], coord[1] + coord[3]), 255)
                anno_coord_dict[anno[i].name].append((coord, temp_mask))

    return anno_coord_dict


def GetAnnoMask(taskId, slideId, MAGNIFICATION, EXCLUDE_TYPES=None, DOWNLOAD_TYPES=None):
    obj = MAGNIFICATION_dict.get(MAGNIFICATION)  ##可选择图片层级
    layerIndex = MG_GetSlideLayer(taskId, slideId, obj)[0]
    metadata = MG_GetSlideMetadata(taskId, slideId)

    ROI, ROIcount = MG_GetTaskROI(taskId)
    ROI_SlideId_dict = {}
    for i in range(ROIcount):
        ROI_SlideId_dict.setdefault(ROI[i].slideId, []).append(ROI[i])
    
    anno_mask_dict = {}
    for Roi in ROI_SlideId_dict.get(slideId):
        anno = moticSDK.MG_GetSlideAnnotation(taskId, Roi)
        anno_count = len(anno)
        for i in range(anno_count):
            if anno[i].name in EXCLUDE_TYPES:
                continue
            if DOWNLOAD_TYPES and anno[i].name not in DOWNLOAD_TYPES:
                continue
            if anno[i].type == moticSDK.MG_SlideAnnotationType_CURVECLOSED:
                if anno[i].name not in anno_mask_dict.keys():
                    anno_mask_dict[anno[i].name] = np.zeros((int(metadata.imageHeight / 2 ** layerIndex),
                                                                int(metadata.imageWidth / 2 ** layerIndex)),
                                                                np.uint8)
                pts = []
                for j in range(len(anno[i].pointX)):
                    pts.append([
                        int(anno[i].pointX[j] / 2 ** layerIndex),
                        int(anno[i].pointY[j] / 2 ** layerIndex)
                    ])
                cv2.fillPoly(anno_mask_dict[anno[i].name], np.array([pts]), 255)
            elif anno[i].type == moticSDK.MG_SlideAnnotationType_LINE:
                if anno[i].name not in anno_mask_dict.keys():
                    anno_mask_dict[anno[i].name] = np.zeros((int(metadata.imageHeight / 2 ** layerIndex),
                                                                int(metadata.imageWidth / 2 ** layerIndex)),
                                                                np.uint8)

                coord = int(anno[i].regionX  / 2 ** layerIndex), int(anno[i].regionY  / 2 ** layerIndex), \
                            int(anno[i].regionWidth / 2 ** layerIndex), int(anno[i].regionHeight / 2 ** layerIndex)

                cv2.line(anno_mask_dict[anno[i].name], (coord[0], coord[1]), (coord[0] + coord[2], coord[1] + coord[3]), 255, 10)
    return anno_mask_dict


def DeleteAnnotation(taskId):
    if taskId in dangorous_taskids:
        raise Warning(
            'You are modifying a training set! Please check your taskId carefully.'
        )
    roi, roi_count = MG_GetTaskROI(taskId)
    for i in range(roi_count):
        if not roi[i].isLocked:
            moticSDK.MG_DeleteSlideAnnotation(taskId, roi[i])


@retry(stop=stop_after_attempt(UPLOAD_RETRY_ATTEMPT_TIME), wait=wait_fixed(UPLOAD_RETRY_WAIT_DURATION))
def uploadContours(taskId, roi, contours, scale, color, text='',
                   type=moticSDK.MG_SlideAnnotationType_CURVECLOSED):
    anno = moticSDK.PMG_SlideAnnotation_Vector(len(contours))

    for i, anno_point in enumerate(contours):
        anno[i].type = type
        anno[i].name = text

        anno[i].colorR = color[0]
        anno[i].colorG = color[1]
        anno[i].colorB = color[2]
        anno[i].pointX = moticSDK.Float_Vector(len(anno_point))
        anno[i].pointY = moticSDK.Float_Vector(len(anno_point))
        for j, points in enumerate(anno_point):
            anno[i].pointX[j] = points[0, 0] * scale
            anno[i].pointY[j] = points[0, 1] * scale

    assert moticSDK.MG_AddSlideAnnotation(taskId, roi, anno)


@retry(stop=stop_after_attempt(UPLOAD_RETRY_ATTEMPT_TIME), wait=wait_fixed(UPLOAD_RETRY_WAIT_DURATION))
def uploadAnnotationBoudingBox(taskId, roi, bbox, color, text, description=None,
                               type=moticSDK.MG_SlideAnnotationType_MARQUEERECTANGLE):
    anno = moticSDK.PMG_SlideAnnotation_Vector(1)
    anno[0].type = type

    anno[0].name = text

    anno[0].colorR = color[0]
    anno[0].colorG = color[1]
    anno[0].colorB = color[2]
    anno[0].regionX = float(bbox[0])
    anno[0].regionY = float(bbox[1])
    anno[0].regionWidth = float(bbox[2])
    anno[0].regionHeight = float(bbox[3])

    if description is not None:
        anno[0].description = description
    assert moticSDK.MG_AddSlideAnnotation(taskId, roi, anno)


def getSlideROIByRegion(taskId, slideId, layerIndex, centerX, centerY, regionWidth, regionHeight, align=True, bg=255):
    image = None
    sroi = moticSDK.MG_SlideROI()
    if moticSDK.MG_AllocateSlideROIByRegion(layerIndex, int(centerX - regionWidth / 2), int(centerY - regionHeight / 2),
                                            regionWidth, regionHeight, sroi, align, bg):
        if moticSDK.MG_GetSlideROI(taskId, slideId, sroi):
            buf = bytearray(sroi.pitch * sroi.height)
            sroi.copyRGBBuffer(buf)

            image = np.asarray(buf, dtype="uint8").reshape(sroi.height, sroi.width, 3)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    moticSDK.MG_ReleaseSlideROI(sroi)
    return image

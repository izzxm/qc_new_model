import os
import cv2
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from skimage.color import separate_stains, hed_from_rgb, rgb_from_hed
from skimage import exposure
import math
from scipy.spatial.distance import cdist
from PIL import Image


init_varphi = np.asarray([[0.294, 0.110, 0.894],
                          [0.750, 0.088, 0.425]])


class acd_model(nn.Module):
    def __init__(self, lambda_p=0.002, lambda_b=10, lambda_e=1, eta=0.6, gamma=0.5):
        super().__init__()
        self.lambda_p = lambda_p
        self.lambda_b = lambda_b
        self.lambda_e = lambda_e
        self.eta = eta
        self.gamma = gamma
        self.alpha = nn.Parameter(torch.tensor(init_varphi[0]))
        self.beta = nn.Parameter(torch.tensor(init_varphi[1]))
        self.w1 = nn.Parameter(torch.tensor([1.0, 1.0]))

    def forward(self, input_od):
        sca_mat = torch.stack((torch.cos(self.alpha) * torch.sin(self.beta),
                                    torch.cos(self.alpha) * torch.cos(self.beta), torch.sin(self.alpha)), dim=1)
        cd_mat = torch.linalg.inv(sca_mat)
        w3 = torch.tensor([1.0])
        w = torch.cat((self.w1, w3), dim=0)
        s = torch.matmul(input_od, cd_mat) * w
        h, e, b = torch.split(s, 1, dim=1)

        l_p1 = torch.mean(torch.square(b))
        l_p2 = torch.mean(2 * h * e / (torch.square(h) + torch.square(e)))
        l_b = torch.square((1 - self.eta) * torch.mean(h) - self.eta * torch.mean(e))
        l_e = torch.square(self.gamma - torch.mean(s))

        objective = l_p1 + self.lambda_p * l_p2 + self.lambda_b * l_b + self.lambda_e * l_e

        return objective, cd_mat, w, sca_mat


def bcd(image, scan_mask):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    tmp_mask = (scan_mask > 0) & (hsv[:, :, 2]>30)
    
    scan_mask_flat = np.reshape(tmp_mask, -1)
    sat_flat = np.reshape(hsv[:, :, 1], -1)[scan_mask_flat]
    v_flat = np.reshape(hsv[:, :, 2], -1)[scan_mask_flat]
    hist, bin_edges = np.histogram(sat_flat, bins=255)

    cumsum = np.cumsum(hist)
    if cumsum[0] >= int(sat_flat.shape[0] * 0.05):
        bin_select = 1
    else:
        bin_inedx = cumsum <= int(sat_flat.shape[0] * 0.05)
        bin_select = np.sum(bin_inedx)
    sat_mean = bin_edges[bin_select]
    sat_idx = sat_flat < sat_mean
    v_flat = v_flat[sat_idx]
    v_mean = int(np.mean(v_flat))
    new_hsv = np.copy(hsv)
    new_sat = (np.asarray(hsv[:, :, 1], float) - sat_mean) / (255 - sat_mean) * 255
    new_sat[new_sat < 0] = 0
    new_hsv[:, :, 1] = np.asarray(new_sat, np.uint8)
    new_v = np.asarray(hsv[:, :, 2], float) / v_mean * 255
    new_v[new_v > 255] = 255

    new_hsv[:, :, 2] = np.asarray(new_v, np.uint8)
    bcd_img = cv2.cvtColor(new_hsv, cv2.COLOR_HSV2RGB)

    return bcd_img, new_hsv


def bcd_ihc(image, scan_mask):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    tmp_mask = (scan_mask > 0) & (hsv[:, :, 2]>1)
    
    scan_mask_flat = np.reshape(tmp_mask, -1)
    sat_flat = np.reshape(hsv[:, :, 1], -1)[scan_mask_flat]
    v_flat = np.reshape(hsv[:, :, 2], -1)[scan_mask_flat]
    hist, bin_edges = np.histogram(sat_flat, bins=255)

    cumsum = np.cumsum(hist)
    if cumsum[0] >= int(sat_flat.shape[0] * 0.05):
        bin_select = 1
    else:
        bin_inedx = cumsum <= int(sat_flat.shape[0] * 0.05)
        bin_select = np.sum(bin_inedx)
    sat_mean = bin_edges[bin_select]
    sat_idx = sat_flat < sat_mean
    v_flat = v_flat[sat_idx]
    # v_flat = v_flat[v_flat > 0]
    v_mean = int(np.mean(v_flat))
    new_hsv = np.copy(hsv)
    new_sat = (np.asarray(hsv[:, :, 1], float) - sat_mean) / (255 - sat_mean) * 255
    new_sat[new_sat < 0] = 0
    new_hsv[:, :, 1] = np.asarray(new_sat, np.uint8)
    new_v = np.asarray(hsv[:, :, 2], float) / v_mean * 255
    new_v[new_v > 255] = 255

    new_hsv[:, :, 2] = np.asarray(new_v, np.uint8)
    bcd_img = cv2.cvtColor(new_hsv, cv2.COLOR_HSV2RGB)

    return bcd_img, new_hsv


class ODHistogramColorMatcher:
    def __init__(self, ref_he_path="/media/disk5/hch/project/qc_new_model/referrence_HE.jpg", ref_he_mask_path="/media/disk5/hch/project/qc_new_model/referrence_HE_mask.png", t_scale=100, t_bias=4096):

        self.t_scale = float(t_scale)
        self.t_bias = int(t_bias)
        self.table_size = self.t_bias * 2  # same as your exp_table length

        self.log_table = -np.log((np.arange(0, 256, dtype=np.float32) + 1.0) / 256.0)

        idx = np.arange(0, self.table_size, dtype=np.float32)
        exp_vals = np.exp(-(idx - self.t_bias) / self.t_scale) * 256.0 - 1.0
        exp_vals = np.clip(exp_vals, 0.0, 255.0).astype(np.uint8)
        self.exp_table = exp_vals

        # 先读 HE 图片（BGR）再转 RGB
        he_bgr = cv2.imread(ref_he_path, cv2.IMREAD_COLOR)
        if he_bgr is None:
            raise RuntimeError(f"Cannot read reference HE image: {ref_he_path}")
        ref_he_rgb = cv2.cvtColor(he_bgr, cv2.COLOR_BGR2RGB)

        # ---- store HE reference RGB & mask ----
        if ref_he_rgb.dtype != np.uint8 or ref_he_rgb.ndim != 3 or ref_he_rgb.shape[2] != 3:
            raise ValueError("ref_he_rgb must be uint8, shape (H, W, 3) in RGB")

        self.ref_he_rgb = ref_he_rgb.copy()
        H_ref, W_ref, _ = ref_he_rgb.shape

        if ref_he_mask_path is None:
            self.ref_he_mask = np.ones((H_ref, W_ref), dtype=bool)
        else:
            mask_raw = cv2.imread(ref_he_mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_raw is None:
                raise RuntimeError(f"Cannot read reference HE mask: {ref_he_mask_path}")
            m = (mask_raw != 0)
            if m.shape != (H_ref, W_ref):
                raise ValueError(
                    f"ref_he_mask shape {m.shape} does not match ref_he_rgb {(H_ref, W_ref)}"
                )
            self.ref_he_mask = m

        # ---- precompute HE OD once ----
        self.ref_he_od = self.rgb_to_od(self.ref_he_rgb)
        # flatten tissue OD for using as reference in match_histograms
        self.ref_he_od_tissue = self.ref_he_od[self.ref_he_mask].reshape(-1, 3)

    def rgb_to_od(self, rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must be uint8, shape (H, W, 3)")
        # 利用高级索引查表：每个像素的每个通道用 log_table[0..255]
        od = self.log_table[rgb]
        return od.astype(np.float32)

    def od_to_rgb(self, od):
        # index = od * t_scale + t_bias
        idx = np.round(od * self.t_scale + self.t_bias).astype(np.int32)
        idx = np.clip(idx, 0, self.table_size - 1)
        rgb = self.exp_table[idx]
        return rgb.astype(np.uint8)

    def transform(self, ihc_rgb, ihc_mask=None, keep_background=True):

        if ihc_rgb.dtype != np.uint8 or ihc_rgb.ndim != 3 or ihc_rgb.shape[2] != 3:
            raise ValueError("ihc_rgb must be uint8, shape (H, W, 3)")

        H, W, _ = ihc_rgb.shape

        # handle mask
        if ihc_mask is None:
            mask = np.ones((H, W), dtype=bool)
        else:
            mask = ihc_mask
            if mask.dtype != bool:
                mask = (mask != 0)
            if mask.shape != (H, W):
                raise ValueError(f"ihc_mask shape {mask.shape} does not match ihc_rgb {(H, W)}")

        ihc_od = self.rgb_to_od(ihc_rgb)

        src_od_tissue = ihc_od[mask].reshape(-1, 3)

        matched_od_tissue = exposure.match_histograms(
            src_od_tissue,
            self.ref_he_od_tissue,
            channel_axis=-1
        )

        matched_od = ihc_od.copy()
        matched_od[mask] = matched_od_tissue.reshape(-1, 3)

        if keep_background:
            # 背景使用原始 RGB：这里相当于只对 mask 内用 matched_od，外面用原始 od
            out_rgb = self.od_to_rgb(matched_od)
        else:
            # 整图变色
            out_rgb = self.od_to_rgb(matched_od)

        return out_rgb
    

class StainNormalizer(object):
    def __init__(self, pixel_number=100000, step=300, batch_size=1500):
        self._pn = pixel_number
        self._bs = batch_size
        self._step_per_epoch = int(pixel_number / batch_size)
        self._epoch = int(step / self._step_per_epoch)
        self._l_e = 0.002
        self._template_dc_mat = np.asarray([[1.55877355, -1.14249916, -0.06609201],
                                            [-0.02378101, 1.08270807, -0.24688918],
                                            [-0.07090068, -0.10629006, 1.05193533]])
        self._template_w_mat = [1.3259958028793335, 1.1259983777999878, 1.0]
        self._template_m_mat = np.asarray([[0.66207444, 0.71929322, 0.21041554],
                                           [0.02530057, 0.97287957, 0.2299244],
                                           [0.0471804, 0.14678261, 0.98804295]])

        self.t_scale, self.t_bias = 100, 4096
        self.log_table = -torch.log((torch.arange(0, 256, 1) + 1)/ 256.0)
        self.exp_table = torch.maximum(torch.minimum(
            torch.exp(-(torch.arange(0, self.t_bias*2, 1) - self.t_bias) / self.t_scale) * 256 - 1,
            torch.tensor(255)), torch.tensor(0))


    def fit(self, images):
        opt_cd_mat, opt_w_mat, _ = self.extract_adaptive_cd_params(images)
        self._template_dc_mat = opt_cd_mat
        self._template_w_mat = opt_w_mat

    def transform(self, images):
        if self._template_dc_mat is None:
            raise AssertionError('Run fit function first')

        opt_cd_mat, opt_w_mat, _ = self.extract_adaptive_cd_params(images)
        transform_mat = np.matmul(opt_cd_mat * opt_w_mat,
                                  np.linalg.inv(self._template_dc_mat * self._template_w_mat))

        od = -np.log((np.asarray(images, dtype=float) + 1) / 256.0)
        normed_od = np.matmul(od, transform_mat)
        normed_images = np.exp(-normed_od) * 256 - 1

        return np.maximum(np.minimum(normed_images, 255), 0)

    def he_decomp_and_norm(self, images, mask):
        opt_cd_mat, opt_w_mat, _ = self.extract_adaptive_cd_params(images)

        od = torch.take(self.log_table, torch.tensor(images).long())
        he_od = torch.matmul(od, (torch.tensor(opt_cd_mat * opt_w_mat)).float())
        normed_od = torch.matmul(he_od, torch.tensor(np.linalg.inv(self._template_dc_mat * self._template_w_mat)).float())
        normed_images = np.zeros_like(images)
        for c in range(3):
            normed_od[:,:,c] = normed_od[:,:,c] * (0.34657/torch.mean(normed_od[torch.tensor(mask)]))
            normed_images[:,:,c] = torch.take(self.exp_table, (normed_od[:,:,c]*self.t_scale + self.t_bias).long()).numpy()

        return normed_images, np.maximum(he_od.numpy(), 0)

    def sampling_data(self, images):
        pixels = np.reshape(images, (-1, 3))
        pixels = pixels[np.random.choice(pixels.shape[0], min(self._pn * 20, pixels.shape[0]))]
        od = -np.log((np.asarray(pixels, dtype=float) + 1) / 256.0)
        
        # filter the background pixels (white or black)
        tmp = np.mean(od, axis=1)
        od = od[(tmp > 0.3) & (tmp < -np.log(30 / 256))]
        od = od[np.random.choice(od.shape[0], min(self._pn, od.shape[0]))]

        return od

    def extract_adaptive_cd_params(self, images):
        """
        :param images: RGB uint8 format in shape of [k, m, n, 3], where
                       k is the number of ROIs sampled from a WSI, [m, n] is 
                       the size of ROI.
        """
        od_data = self.sampling_data(images)
        opt_cd = None
        opt_w = None
        opt_m = None
        model = acd_model()

        input_od = torch.tensor(od_data)
        optimizer = optim.Adagrad(model.parameters(), lr=0.02)
        for step in range(100):
            objective, opt_cd, opt_w, opt_m = model(input_od)
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()

        opt_w = opt_w.detach().numpy().tolist()
        opt_cd = opt_cd.detach().numpy()
        opt_m = opt_m.detach().numpy()

        return opt_cd, opt_w, opt_m

    


    
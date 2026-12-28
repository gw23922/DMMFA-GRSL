#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DMMFA: Directional Mask-Aware Mamba for Hyperspectral Image Super-Resolution
Implementation of Directional Mask-Aware Mamba and Cross-Scale Feature Aggregation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


class ChannelAttention(nn.Module):

    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.attention(x)
        return x * y


class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avg_out, max_out], dim=1)
        attention = self.conv(attention)
        return x * self.sigmoid(attention)


class DepthwiseSeparableConv(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
                                   stride, padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class SelectiveScan2D(nn.Module):

    def __init__(self, d_model, d_state=16, d_conv=3, expand=2.0):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
        )
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        self.A_log = nn.Parameter(torch.randn(self.d_inner, self.d_state))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):

        if torch.isnan(x).any():
            print("SelectiveScan2D: input contains NaN; replacing NaN values.")
            x = torch.nan_to_num(x, nan=0.0)
        B, H, W, C = x.shape
        L = H * W
        K = 4

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))

        x_hwwh = torch.stack(
            [x.flatten(2), x.transpose(2, 3).flatten(2)],
            dim=1
        )
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        xs = xs.permute(0, 1, 3, 2)
        x_dbl = self.x_proj(xs)
        dt, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)

        dt = self.dt_proj(dt)
        dt = dt.permute(0, 1, 3, 2)

        xs = xs.permute(0, 1, 3, 2).reshape(B, -1, L)
        dt = dt.reshape(B, -1, L)
        Bs = Bs.reshape(B, K, -1, L)
        Cs = Cs.reshape(B, K, -1, L)

        A = -torch.exp(self.A_log.float())
        A = A.repeat(K, 1)
        D = self.D.float().repeat(K)

        ys = selective_scan_fn(
            xs, dt, A, Bs, Cs, D,
            delta_softplus=True,
        ).view(B, K, -1, L)

        y = ys.sum(dim=1)
        y = y.transpose(1, 2).reshape(B, H, W, -1)

        y = self.out_norm(y)
        y = y * F.silu(z)
        y = self.out_proj(y)

        if torch.isnan(y).any():
            print("SelectiveScan2D: output contains NaN; replacing NaN values.")
            y = torch.nan_to_num(y, nan=0.0)

        return y


class DirectionalMaskAwareMamba(nn.Module):

    def __init__(self, in_chans, embed_dim, attention_type='channel', d_state=16):
        super(DirectionalMaskAwareMamba, self).__init__()
        self.embed_dim = embed_dim
        self.attention_type = attention_type

        self.stem = nn.Conv2d(in_chans, embed_dim, kernel_size=3, stride=1, padding=1)

        self.depthwise_sep_convs = nn.ModuleList([
            DepthwiseSeparableConv(embed_dim, embed_dim) for _ in range(4)
        ])

        if attention_type == 'channel':
            self.attentions = nn.ModuleList([
                ChannelAttention(embed_dim, embed_dim // 16) for _ in range(4)
            ])
        else:  # spatial
            self.attentions = nn.ModuleList([
                SpatialAttention() for _ in range(4)
            ])

        self.directional_masks = nn.ParameterList([
            nn.Parameter(torch.ones(1, embed_dim, 1, 1)),  # 水平
            nn.Parameter(torch.ones(1, embed_dim, 1, 1)),  # 垂直
            nn.Parameter(torch.ones(1, embed_dim, 1, 1)),  # 水平翻转
            nn.Parameter(torch.ones(1, embed_dim, 1, 1))  # 垂直翻转
        ])

        self.selective_scan = SelectiveScan2D(d_model=embed_dim, d_state=d_state)

        self.output = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1)

    def expand_to_four_directions(self, x):

        B, C, H, W = x.shape

        x_h = x  # 水平 [B, C, H, W]
        x_v = x.transpose(2, 3)  # 垂直 [B, C, W, H]
        x_hf = torch.flip(x, dims=[3])  # 水平翻转 [B, C, H, W]
        x_vf = torch.flip(x, dims=[2]).transpose(2, 3)  # 垂直翻转 [B, C, W, H]

        return [x_h, x_v, x_hf, x_vf]

    def apply_directional_masks(self, directional_features):

        masked_features = []
        for i, feat in enumerate(directional_features):
            masked_feat = feat * self.directional_masks[i]
            masked_features.append(masked_feat)
        return masked_features

    def reverse_directions(self, directional_features):

        x_h, x_v, x_hf, x_vf = directional_features

        x_v = x_v.transpose(2, 3)  # [B, C, W, H] → [B, C, H, W]
        x_vf = x_vf.transpose(2, 3)  # [B, C, W, H] → [B, C, H, W]
        x_hf = torch.flip(x_hf, dims=[3])  # 反翻转
        x_vf = torch.flip(x_vf, dims=[2])  # 反翻转

        return x_h, x_v, x_hf, x_vf

    def forward(self, x):

        if torch.isnan(x).any():
            print("DirectionalMaskAwareMamba: input contains NaN; replacing NaN values.")
            x = torch.nan_to_num(x, nan=0.0)

        x = self.stem(x)  # [B, in_chans, H, W] → [B, embed_dim, H, W]

        directional_features = self.expand_to_four_directions(x)

        processed_features = []
        for i, feat in enumerate(directional_features):
            B, C, H_dir, W_dir = feat.shape

            feat = self.depthwise_sep_convs[i](feat)  # [B, C, H_dir, W_dir] → [B, C, H_dir, W_dir]

            feat = self.attentions[i](feat)  # [B, C, H_dir, W_dir] → [B, C, H_dir, W_dir]

            processed_features.append(feat)

            # 4. Apply learnable directional masks
        masked_features = self.apply_directional_masks(processed_features)
        # To disable masks for an ablation, use: masked_features = processed_features

        selective_scan_outputs = []
        for feat in masked_features:

            feat_ss2d = feat.permute(0, 2, 3, 1)

            feat_ss2d = self.selective_scan(feat_ss2d)  # [B, H_dir, W_dir, C] → [B, H_dir, W_dir, C]

            feat_ss2d = feat_ss2d.permute(0, 3, 1, 2)
            selective_scan_outputs.append(feat_ss2d)

        reversed_features = self.reverse_directions(selective_scan_outputs)

        output = sum(reversed_features)  # [B, C, H, W]

        output = self.output(output)  # [B, embed_dim, H, W]

        if torch.isnan(output).any():
            print("DirectionalMaskAwareMamba: output contains NaN; replacing NaN values.")
            output = torch.nan_to_num(output, nan=0.0)

        return output


class CrossScaleFeatureAggregation(nn.Module):

    def __init__(self, in_channels, num_bands):
        super(CrossScaleFeatureAggregation, self).__init__()

        self.down1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1)  # 保持3x3
        self.down2 = nn.Conv2d(in_channels, in_channels, kernel_size=5, stride=2, padding=2)  # 改为5x5

        self.detail_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

        self.up1 = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=4, stride=2, padding=1)
        self.up2 = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=8, stride=4, padding=2)

        self.fusion_conv = nn.Conv2d(in_channels * 3, in_channels, kernel_size=1, stride=1, padding=0)
        self.enhance_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.output_conv = nn.Conv2d(in_channels, num_bands, kernel_size=3, stride=1, padding=1)

        self.silu = nn.SiLU()

    def forward(self, x):

        target_h, target_w = x.shape[2], x.shape[3]

        f1 = self.down1(x)  # H/2 x W/2 x C
        f2 = self.down2(f1)  # H/4 x W/4 x C

        f3 = self.detail_conv(x)

        f1_up = self.up1(f1)
        f2_up = self.up2(f2)

        if f1_up.shape[2:] != (target_h, target_w):
            f1_up = F.interpolate(f1_up, size=(target_h, target_w), mode='bilinear', align_corners=False)
        if f2_up.shape[2:] != (target_h, target_w):
            f2_up = F.interpolate(f2_up, size=(target_h, target_w), mode='bilinear', align_corners=False)

        fused = torch.cat([f1_up, f2_up, f3], dim=1)  # H x W x 3C

        fused = self.fusion_conv(fused)  # H x W x C
        enhanced = self.silu(self.enhance_conv(fused))
        output = self.output_conv(enhanced)  # H x W x B
        return output

class DMMFA(nn.Module):

    def __init__(self, nf=64, hsi_bands=31, msi_bands=3, scale_factor=8):
        super(DMMFA, self).__init__()
        self.nf = nf
        self.hsi_bands = hsi_bands
        self.msi_bands = msi_bands
        self.scale_factor = scale_factor

        self.hsi_projection = nn.Sequential(
            nn.Conv2d(hsi_bands, nf, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, kernel_size=3, stride=1, padding=1)
        )

        self.msi_projection = nn.Sequential(
            nn.Conv2d(msi_bands, nf, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, kernel_size=3, stride=1, padding=1)
        )

        self.hsi_dm_mamba_blocks = nn.Sequential(
            DirectionalMaskAwareMamba(in_chans=nf, embed_dim=nf, attention_type='channel', d_state=32),
            DirectionalMaskAwareMamba(in_chans=nf, embed_dim=nf, attention_type='channel', d_state=32),
            DirectionalMaskAwareMamba(in_chans=nf, embed_dim=nf, attention_type='channel', d_state=32)
        )

        self.msi_dm_mamba_blocks = nn.Sequential(
            DirectionalMaskAwareMamba(in_chans=nf, embed_dim=nf, attention_type='spatial', d_state=32),
            DirectionalMaskAwareMamba(in_chans=nf, embed_dim=nf, attention_type='spatial', d_state=32),
            DirectionalMaskAwareMamba(in_chans=nf, embed_dim=nf, attention_type='spatial', d_state=32)
        )

        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False),
            nn.Conv2d(nf, nf, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True)
        )

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(nf * 2, nf, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True)
        )


        self.csfa = CrossScaleFeatureAggregation(in_channels=nf, num_bands=hsi_bands)

    def forward(self, lr_hsi, hr_msi):
        # 特征投影
        hsi_features = self.hsi_projection(lr_hsi)
        msi_features = self.msi_projection(hr_msi)

        # 多级Mamba特征提取
        hsi_enhanced = self.hsi_dm_mamba_blocks(hsi_features)
        msi_enhanced = self.msi_dm_mamba_blocks(msi_features)

        # HSI特征上采样
        hsi_upsampled = self.upsample(hsi_enhanced)

        # 特征融合 - 拼接而不是相加
        fused_features = torch.cat([hsi_upsampled, msi_enhanced], dim=1)
        fused_features = self.fusion_conv(fused_features)

        # Reconstruction with CSFA
        fused_hsi = self.csfa(fused_features)

        return fused_hsi


def define_msi2s(*args, **kwargs):

    raise NotImplementedError("This function is no longer used in the new architecture")


def define_s2img(*args, **kwargs):

    raise NotImplementedError("This function is no longer used in the new architecture")


def define_lr2s(*args, **kwargs):

    raise NotImplementedError("This function is no longer used in the new architecture")


def define_psf(scale, gpu_ids):

    class DynamicPSF(nn.Module):
        def __init__(self, scale):
            super(DynamicPSF, self).__init__()
            self.scale = scale
            self.downsample_layers = {}

        def forward(self, x):
            B, C, H, W = x.shape
            device = x.device

            # 如果还没有为这个通道数创建层，则创建
            if C not in self.downsample_layers:
                weight = torch.ones(C, 1, self.scale, self.scale, device=device) / (self.scale * self.scale)
                downsample = nn.Conv2d(
                    C, C, kernel_size=self.scale, stride=self.scale,
                    padding=0, groups=C, bias=False
                )
                downsample.weight = nn.Parameter(weight)
                downsample.weight.requires_grad = False
                downsample.to(device)
                self.downsample_layers[C] = downsample

            return self.downsample_layers[C](x)

    return DynamicPSF(scale).to(gpu_ids)


class FixedPSF(nn.Module):

    def __init__(self, kernel, scale):
        super().__init__()
        self.scale = scale
        # kernel: [C, 1, kh, kw] 或 [1, 1, kh, kw]
        self.register_buffer('kernel', kernel)

    def forward(self, x):
        B, C, H, W = x.shape
        # 如果 kernel 是单通道，扩展到 C 个通道组
        if self.kernel.shape[0] == 1:
            kernel = self.kernel.repeat(C, 1, 1, 1)
        else:
            kernel = self.kernel
        return F.conv2d(x, kernel, stride=self.scale, groups=C)

# 新加的
def define_psf_from_kernel(kernel, scale, device):

    if isinstance(kernel, np.ndarray):
        kernel = torch.from_numpy(kernel).float()
    # 确保形状为 [C, 1, kh, kw] 或 [1, 1, kh, kw]
    if kernel.dim() == 2:
        kernel = kernel.unsqueeze(0).unsqueeze(0)
    elif kernel.dim() == 3:
        # 假设 [C, kh, kw]
        kernel = kernel.unsqueeze(1)
    kernel = kernel.to(device)
    return FixedPSF(kernel, scale)

def define_hr2msi(sp_matrix, device):

    class HR2MSI(nn.Module):
        def __init__(self, sp_matrix, device):
            super(HR2MSI, self).__init__()
            # 确保光谱响应矩阵是正确的形状 [HSI_bands, MSI_bands]
            self.sp_matrix = torch.from_numpy(sp_matrix).float().to(device)
            self.register_buffer('sp_matrix_buffer', self.sp_matrix)  # 确保在保存模型时包含这个参数

        def forward(self, x):
            # x: [B, HSI_bands, H, W]
            B, C, H, W = x.shape

            # 重塑为 [B*H*W, HSI_bands]
            x_reshaped = x.permute(0, 2, 3, 1).reshape(-1, C)

            # 应用光谱响应矩阵 [B*H*W, HSI_bands] × [HSI_bands, MSI_bands] = [B*H*W, MSI_bands]
            msi = torch.matmul(x_reshaped, self.sp_matrix)

            # 重塑回 [B, MSI_bands, H, W]
            msi = msi.reshape(B, H, W, -1).permute(0, 3, 1, 2)
            return msi

    return HR2MSI(sp_matrix, device)


class SumToOneLoss(nn.Module):

    def __init__(self):
        super(SumToOneLoss, self).__init__()
        self.eps = 1e-8

    def forward(self, x):
        # 添加数值稳定性
        x_safe = torch.clamp(x, min=self.eps, max=1 - self.eps)
        sum_per_pixel = torch.sum(x_safe, dim=1)
        return torch.mean(torch.abs(1.0 - sum_per_pixel))


class SparseKLloss(nn.Module):

    def __init__(self):
        super(SparseKLloss, self).__init__()
        self.eps = 1e-8

    def forward(self, x):
        # 添加数值稳定性
        x_safe = torch.clamp(x, min=self.eps, max=1 - self.eps)
        return torch.mean(torch.sum(x_safe * torch.log(x_safe + self.eps), dim=1))
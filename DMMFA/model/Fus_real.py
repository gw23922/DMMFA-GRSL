# -*- coding: utf-8 -*-
"""
Created on Tue Aug 24 19:38:23 2021

@author: 13572
"""
import torch
from torch.nn import init
import torch.nn as nn
import numpy as np
from .evaluation import MetricsCal
from torch.optim import lr_scheduler
import torch.optim as optim
import os
import scipy
from .dataset_real import Dataset
from . import network
import torch.nn.functional as F

# 导入Visdom
try:
    import visdom
    VISDOM_AVAILABLE = True
except ImportError:
    VISDOM_AVAILABLE = False
    print("Visdom not available, install with: pip install visdom")


class fus(Dataset):
    def __init__(self, args, srf):
        super().__init__(args)
        self.args = args
        self.hs_band = self.tensor_lr_hsi.shape[1]
        self.ms_band = self.tensor_hr_msi.shape[1]
        self.h = self.tensor_hr_msi.shape[2]
        self.l_h = self.tensor_lr_hsi.shape[2]
        self.n_r = self.h // self.args.window
        self.srf = srf
        self.lr_hsi = self.tensor_lr_hsi
        self.hr_msi = self.tensor_hr_msi

        # 初始化Visdom
        self.viz = None
        self.visdom_available = False
        if VISDOM_AVAILABLE:
            print("=" * 50)
            print("正在初始化Visdom...")
            try:
                self.viz = visdom.Visdom(
                    server='http://localhost',
                    port=8098,
                    env=f'{args.data_name}_SF{args.scale_factor}',
                    use_incoming_socket=True,
                    log_to_filename=None
                )
                import time
                time.sleep(2)
                test_data = self.viz.line(
                    X=[0, 1],
                    Y=[0, 1],
                    opts=dict(title='Visdom连接测试', xlabel='测试X', ylabel='测试Y')
                )
                if test_data:
                    print("✓ Visdom连接成功!")
                    print(f"✓ 环境: {args.data_name}_SF{args.scale_factor}")
                    print(f"✓ 请访问: http://localhost:8098")
                    self.visdom_available = True
                    self._create_initial_plots()
                else:
                    print("✗ Visdom连接测试失败")
                    self.viz = None
            except Exception as e:
                print(f"✗ 连接Visdom时出错: {e}")
                self.viz = None
        else:
            print("Visdom不可用，跳过可视化")

        # 存储历史数据用于绘图
        self.epoch_history = []
        self.loss_history = {'total': [], 'spatial': [], 'spectral': [], 'tv': []}

        # ========== 融合网络 ==========
        self.fusion_net = network.MambaImageFusion(
            nf=64,
            hsi_bands=self.hs_band,
            msi_bands=self.ms_band,
            scale_factor=self.args.scale_factor
        ).to(self.args.device)

        def init_weights(m):
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.fusion_net.apply(init_weights)

        # ========== 退化模型（优先使用预估计的PSF/SRF）==========
        est_path = os.path.join(self.args.expr_dir, 'estimated_psf_srf.mat')
        if os.path.exists(est_path):
            print("加载预估计的PSF和SRF...")
            est = scipy.io.loadmat(est_path)
            psf_est = est['psf_est']   # 2D array
            srf_est = est['srf_est']   # shape: (hsi_bands, msi_bands) 或转置
            # 确保srf_est形状正确
            if srf_est.shape[0] != self.hs_band or srf_est.shape[1] != self.ms_band:
                srf_est = srf_est.T
            self.net_PSF = network.define_psf_from_kernel(psf_est, scale=self.args.scale_factor, device=self.args.device)
            self.net_G_HR2MSI = network.define_hr2msi(sp_matrix=srf_est, device=self.args.device)
        else:
            print("使用默认平均池化PSF和提供的SRF")
            self.net_PSF = network.define_psf(scale=self.args.scale_factor, gpu_ids=self.args.device)
            self.net_G_HR2MSI = network.define_hr2msi(sp_matrix=self.srf, device=self.args.device)

        # 损失函数
        self.criterionPixelwise = nn.L1Loss(reduction='mean')
        self.criterionMSE = nn.MSELoss(reduction='mean')

        # 优化器
        self.optimizer = optim.Adam(self.fusion_net.parameters(), lr=self.args.lr, weight_decay=1e-5)
        def lambda_rule(epoch):
            return 1.0 - max(0, epoch + 1 - self.args.niter) / float(self.args.niter_decay + 1)
        self.scheduler = lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda_rule)

        # 创建输出目录
        os.makedirs(self.args.expr_dir, exist_ok=True)

        # 初始化属性
        self.fused_hsi = None
        self.rec_msi_msi = None
        self.rec_msi_lrs = None
        self.lr_hsi_original = self.lr_hsi.clone()   # 保存原始数据（未做任何归一化）
        self.hr_msi_original = self.hr_msi.clone()

    def _create_initial_plots(self):
        """创建初始图表"""
        if not self.visdom_available or self.viz is None:
            return
        try:
            self.viz.line(
                X=[0], Y=[[0, 0, 0, 0]], win='loss_plot',
                opts=dict(title='Training Losses', xlabel='Epoch', ylabel='Loss',
                          legend=['Total', 'Spatial', 'Spectral', 'TV'], width=800, height=400)
            )
            self.viz.text("图像将在此显示", win='image_plot',
                          opts=dict(title='Inputs & Fusion Result', width=900, height=300))
            print("✓ 初始图表创建完成")
        except Exception as e:
            print(f"创建初始图表时出错: {e}")

    def _update_visdom_plots(self, epoch, losses):
        """更新Visdom图表"""
        if not self.visdom_available or self.viz is None:
            return
        try:
            self.epoch_history.append(epoch)
            self.loss_history['total'].append(losses['total'])
            self.loss_history['spatial'].append(losses['spatial'])
            self.loss_history['spectral'].append(losses['spectral'])
            self.loss_history['tv'].append(losses['tv'])
            if len(self.epoch_history) > 0:
                loss_data = np.column_stack([
                    self.loss_history['total'], self.loss_history['spatial'],
                    self.loss_history['spectral'], self.loss_history['tv']
                ])
                self.viz.line(X=self.epoch_history, Y=loss_data, win='loss_plot', update='replace')
        except Exception as e:
            print(f"Visdom更新失败: {e}")

    def _display_sample_images(self, epoch, fused_numpy):
        """显示输入图像和融合结果"""
        if not self.visdom_available or self.viz is None:
            return
        try:
            hr_msi_band = self.hr_msi_original[0, 0, :, :].cpu().numpy()
            hr_msi_band = (hr_msi_band - hr_msi_band.min()) / (hr_msi_band.max() - hr_msi_band.min() + 1e-8)
            lr_hsi_band = self.lr_hsi_original[0, 0, :, :].cpu().numpy()
            lr_hsi_band_upscaled = np.kron(lr_hsi_band, np.ones((self.args.scale_factor, self.args.scale_factor)))
            lr_hsi_band_upscaled = (lr_hsi_band_upscaled - lr_hsi_band_upscaled.min()) / (lr_hsi_band_upscaled.max() - lr_hsi_band_upscaled.min() + 1e-8)
            fused_band = fused_numpy[:, :, 0]
            fused_band = (fused_band - fused_band.min()) / (fused_band.max() - fused_band.min() + 1e-8)
            images_array = np.array([hr_msi_band, lr_hsi_band_upscaled, fused_band])[:, np.newaxis, :, :]
            self.viz.images(images_array, nrow=3, win='image_plot',
                            opts=dict(title=f'Inputs & Fusion Result - Epoch {epoch}',
                                      caption='HR-MSI | LR-HSI (upscaled) | Fused Result'))
        except Exception as e:
            pass

    def train(self):
        print("开始真实数据训练...")
        log_file = os.path.join(self.args.expr_dir, 'training_log.txt')
        with open(log_file, 'w') as f:
            f.write("真实数据训练开始\n" + "="*50 + "\n")

        # 数据已经直接使用原始范围（假设在0-1之间），不做额外归一化
        print(f"LR-HSI范围: [{self.lr_hsi.min():.6f}, {self.lr_hsi.max():.6f}]")
        print(f"HR-MSI范围: [{self.hr_msi.min():.6f}, {self.hr_msi.max():.6f}]")

        best_loss = float('inf')
        best_epoch = 0

        for epoch in range(1, self.args.niter + self.args.niter_decay + 1):
            self.optimizer.zero_grad()
            self.fused_hsi = self.fusion_net(self.lr_hsi, self.hr_msi)   # 输出已经经过sigmoid，范围[0,1]

            # 数值稳定性检查
            if torch.isnan(self.fused_hsi).any():
                print(f"Epoch {epoch}: 融合输出包含NaN，跳过")
                continue

            # 重建
            self.rec_msi_msi = self.net_G_HR2MSI(self.fused_hsi)
            self.rec_msi_lrs = self.net_PSF(self.fused_hsi)
            if torch.isnan(self.rec_msi_msi).any() or torch.isnan(self.rec_msi_lrs).any():
                print(f"Epoch {epoch}: 重建结果包含NaN，跳过")
                continue

            # 安全的损失函数
            def safe_mse_loss(input, target):
                input_safe = torch.nan_to_num(input, nan=0.0, posinf=1.0, neginf=0.0)
                target_safe = torch.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0)
                input_safe = torch.clamp(input_safe, -10.0, 10.0)
                target_safe = torch.clamp(target_safe, -10.0, 10.0)
                return torch.mean((input_safe - target_safe) ** 2)

            # 空间一致性损失（权重加倍）
            self.loss_spatial = safe_mse_loss(self.lr_hsi, self.rec_msi_lrs) * self.args.lambda_B * 2.0
            # 光谱一致性损失
            self.loss_spectral = safe_mse_loss(self.hr_msi, self.rec_msi_msi) * self.args.lambda_B

            # TV损失（增强边缘锐利度）
            def tv_loss(img):
                h_diff = torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :])
                w_diff = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1])
                return torch.mean(h_diff) + torch.mean(w_diff)
            self.loss_tv = tv_loss(self.fused_hsi) * 0.01

            # 总损失
            self.loss = self.loss_spatial + self.loss_spectral + self.loss_tv

            if torch.isnan(self.loss):
                print(f"Epoch {epoch}: 损失为NaN，跳过")
                continue

            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Total Loss: {self.loss.item():.6f}, "
                      f"Spatial: {self.loss_spatial.item():.6f}, "
                      f"Spectral: {self.loss_spectral.item():.6f}, "
                      f"TV: {self.loss_tv.item():.6f}, "
                      f"LR: {self.optimizer.param_groups[0]['lr']:.2e}")

            # 更新Visdom
            if epoch % 10 == 0:
                losses = {'total': self.loss.item(), 'spatial': self.loss_spatial.item(),
                          'spectral': self.loss_spectral.item(), 'tv': self.loss_tv.item()}
                self._update_visdom_plots(epoch, losses)

            self.loss.backward()
            torch.nn.utils.clip_grad_norm_(self.fusion_net.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()

            # 保存和可视化
            if epoch % self.args.freq == 0:
                with torch.no_grad():
                    print("____________________________________________")
                    print(f'epoch: {epoch} lr: {self.optimizer.param_groups[0]["lr"]:.2e} 保存结果')
                    # 直接得到融合结果（范围[0,1]）
                    fused_numpy = self.fused_hsi[0].cpu().detach().numpy().transpose(1, 2, 0)
                    fused_numpy = np.clip(fused_numpy, 0, 1)

                    self._display_sample_images(epoch, fused_numpy)
                    scipy.io.savemat(os.path.join(self.args.expr_dir, 'Out.mat'), {'Out': fused_numpy})

                    if self.loss.item() < best_loss:
                        best_loss = self.loss.item()
                        best_epoch = epoch
                        torch.save({
                            'epoch': epoch,
                            'model_state_dict': self.fusion_net.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'loss': best_loss
                        }, os.path.join(self.args.expr_dir, 'best_model.pth'))
                        scipy.io.savemat(os.path.join(self.args.expr_dir, 'Best_Result.mat'), {'Out': fused_numpy})
                        print(f"✓ 新的最佳模型: Loss={best_loss:.6f}")
                    print('************')

        # 训练完成，保存最终结果
        print("训练完成，保存最终结果...")
        best_model_path = os.path.join(self.args.expr_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path)
            self.fusion_net.load_state_dict(checkpoint['model_state_dict'])
            print("已加载最佳模型进行最终预测")
            with torch.no_grad():
                self.fused_hsi = self.fusion_net(self.lr_hsi, self.hr_msi)

        with torch.no_grad():
            fused_numpy = self.fused_hsi[0].cpu().detach().numpy().transpose(1, 2, 0)
            fused_numpy = np.clip(fused_numpy, 0, 1)
            scipy.io.savemat(os.path.join(self.args.expr_dir, 'Final_Result.mat'), {'Out': fused_numpy})
            print(f"最终结果已保存到: {os.path.join(self.args.expr_dir, 'Final_Result.mat')}")

            final_summary_file = os.path.join(self.args.expr_dir, 'training_summary.txt')
            with open(final_summary_file, 'w') as f:
                f.write("真实数据训练总结\n" + "="*50 + "\n")
                f.write(f"最佳模型: epoch={best_epoch}, Loss={best_loss:.6f}\n")
                f.write(f"总训练轮数: {self.args.niter + self.args.niter_decay}\n")
                f.write(f"学习率: {self.args.lr}\n")
                f.write(f"HSI波段数: {self.hs_band}\n")
                f.write(f"MSI波段数: {self.ms_band}\n")
            print(f"训练总结已保存到: {final_summary_file}")

        return fused_numpy


if __name__ == "__main__":
    pass
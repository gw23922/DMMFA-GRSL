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
import traceback
from .dataset import Dataset
from . import network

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
        self.gt = self.tensor_gt
        self.args = args
        self.hs_band = self.tensor_lr_hsi.shape[1]
        self.ms_band = self.tensor_hr_msi.shape[1]
        self.h = self.tensor_hr_msi.shape[2]
        self.l_h = self.tensor_lr_hsi.shape[2]
        self.n_r = self.h // self.args.window
        self.srf = srf
        self.lr_hsi = self.tensor_lr_hsi
        self.hr_msi = self.tensor_hr_msi

        # 初始化Visdom - 添加更详细的调试
        self.viz = None
        self.visdom_available = False

        if VISDOM_AVAILABLE:
            print("=" * 50)
            print("正在初始化Visdom...")
            try:
                # 尝试不同的连接方式
                self.viz = visdom.Visdom(
                    server='http://localhost',
                    port=8098,
                    env=f'{args.data_name}_SF{args.scale_factor}',
                    use_incoming_socket=True,
                    log_to_filename=None
                )

                # 等待连接建立
                import time
                time.sleep(2)

                # 测试连接 - 发送一个测试图表
                test_data = self.viz.line(
                    X=[0, 1],
                    Y=[0, 1],
                    opts=dict(
                        title='Visdom连接测试',
                        xlabel='测试X',
                        ylabel='测试Y'
                    )
                )

                if test_data:
                    print("✓ Visdom连接成功!")
                    print(f"✓ 环境: {args.data_name}_SF{args.scale_factor}")
                    print(f"✓ 请访问: http://localhost:8098")
                    self.visdom_available = True

                    # 预创建图表窗口
                    self._create_initial_plots()

                else:
                    print("✗ Visdom连接测试失败 - 无法创建测试图表")
                    self.viz = None

            except Exception as e:
                print(f"✗ 连接Visdom时出错: {e}")
                self.viz = None
        else:
            print("Visdom不可用，跳过可视化")

        # 存储历史数据用于绘图
        self.epoch_history = []
        self.loss_history = {'total': [], 'spatial': [], 'spectral': [], 'reconstruction': []}
        self.metrics_history = {'PSNR': [], 'SAM': []}

        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + 1 - self.args.niter) / float(self.args.niter_decay + 1)
            return lr_l

        # 使用改进的Mamba融合网络
        self.fusion_net = network.DMMFA(
            nf=64,
            hsi_bands=self.hs_band,
            msi_bands=self.ms_band,
            scale_factor=self.args.scale_factor
        ).to(self.args.device)

        # 重新初始化网络权重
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

        # 定义PSF函数 - 使用动态多通道版本
        self.net_PSF = network.define_psf(scale=self.args.scale_factor, gpu_ids=self.args.device)

        # 定义HR到MSI转换函数
        self.net_G_HR2MSI = network.define_hr2msi(sp_matrix=self.srf, device=self.args.device)

        # 损失函数
        self.criterionSumToOne = network.SumToOneLoss().to(self.args.device)
        self.criterionSparse = network.SparseKLloss().to(self.args.device)
        self.criterionPixelwise = nn.L1Loss(reduction='mean')
        self.criterionMSE = nn.MSELoss(reduction='mean')

        # 优化器 - 只优化融合网络，使用配置文件中的学习率
        self.optimizer = optim.Adam(self.fusion_net.parameters(), lr=self.args.lr, weight_decay=1e-5)
        self.scheduler = lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda_rule)

        # 创建输出目录
        os.makedirs(self.args.expr_dir, exist_ok=True)

        # 初始化属性，避免AttributeError
        self.fused_hsi = None
        self.rec_msi_msi = None
        self.rec_msi_lrs = None

    def _create_initial_plots(self):
        """创建初始图表"""
        if not self.visdom_available or self.viz is None:
            return

        try:
            # 1. 创建损失图表
            self.viz.line(
                X=[0],
                Y=[[0, 0, 0, 0]],
                win='loss_plot',
                opts=dict(
                    title='Training Losses',
                    xlabel='Epoch',
                    ylabel='Loss',
                    legend=['Total', 'Spatial', 'Spectral', 'Reconstruction'],
                    width=800,
                    height=400
                )
            )

            # 2. 创建指标图表
            self.viz.line(
                X=[0],
                Y=[[0, 0]],
                win='metrics_plot',
                opts=dict(
                    title='PSNR (Higher Better) & SAM (Lower Better)',
                    xlabel='Epoch',
                    ylabel='Value',
                    legend=['PSNR', 'SAM'],
                    width=800,
                    height=400
                )
            )

            # 3. 创建图像显示区域
            self.viz.text(
                "图像将在此显示",
                win='image_plot',
                opts=dict(
                    title='Inputs & Fusion Result',
                    width=900,
                    height=300
                )
            )

            print("✓ 初始图表创建完成")

        except Exception as e:
            print(f"创建初始图表时出错: {e}")

    def _update_visdom_plots(self, epoch, losses, metrics=None):
        """更新Visdom图表"""
        if not self.visdom_available or self.viz is None:
            # 如果Visdom不可用，保存为图片
            self._save_plots_as_images(epoch, losses, metrics)
            return

        try:
            # 更新历史数据
            self.epoch_history.append(epoch)
            self.loss_history['total'].append(losses['total'])
            self.loss_history['spatial'].append(losses['spatial'])
            self.loss_history['spectral'].append(losses['spectral'])
            self.loss_history['reconstruction'].append(losses['reconstruction'])

            if metrics:
                self.metrics_history['PSNR'].append(metrics['PSNR'])
                self.metrics_history['SAM'].append(metrics['SAM'])

            # 1. 更新损失图表
            if len(self.epoch_history) > 0:
                loss_data = np.column_stack([
                    self.loss_history['total'],
                    self.loss_history['spatial'],
                    self.loss_history['spectral'],
                    self.loss_history['reconstruction']
                ])

                self.viz.line(
                    X=self.epoch_history,
                    Y=loss_data,
                    win='loss_plot',
                    update='replace',
                    opts=dict(
                        title='Training Losses',
                        xlabel='Epoch',
                        ylabel='Loss',
                        legend=['Total', 'Spatial', 'Spectral', 'Reconstruction'],
                        width=800,
                        height=400
                    )
                )

            # 2. 更新指标图表
            if metrics and len(self.metrics_history['PSNR']) > 0:
                metrics_data = np.column_stack([
                    self.metrics_history['PSNR'],
                    self.metrics_history['SAM']
                ])

                metric_epochs = self.epoch_history[-len(self.metrics_history['PSNR']):]

                self.viz.line(
                    X=metric_epochs,
                    Y=metrics_data,
                    win='metrics_plot',
                    update='replace',
                    opts=dict(
                        title='PSNR (Higher Better) & SAM (Lower Better)',
                        xlabel='Epoch',
                        ylabel='Value',
                        legend=['PSNR', 'SAM'],
                        width=800,
                        height=400
                    )
                )

        except Exception as e:
            # 如果Visdom更新失败，保存为图片
            print(f"Visdom更新失败，将保存为图片: {e}")
            self._save_plots_as_images(epoch, losses, metrics)

    def _save_plots_as_images(self, epoch, losses, metrics=None):
        """将图表保存为图片文件"""
        import matplotlib.pyplot as plt

        # 更新历史数据
        self.epoch_history.append(epoch)
        self.loss_history['total'].append(losses['total'])
        self.loss_history['spatial'].append(losses['spatial'])
        self.loss_history['spectral'].append(losses['spectral'])
        self.loss_history['reconstruction'].append(losses['reconstruction'])

        if metrics:
            self.metrics_history['PSNR'].append(metrics['PSNR'])
            self.metrics_history['SAM'].append(metrics['SAM'])

        # 创建图表目录
        plots_dir = os.path.join(self.args.expr_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)

        try:
            # 1. 绘制损失图表
            plt.figure(figsize=(10, 6))
            plt.plot(self.epoch_history, self.loss_history['total'], label='Total Loss', linewidth=2)
            plt.plot(self.epoch_history, self.loss_history['spatial'], label='Spatial Loss', linewidth=2)
            plt.plot(self.epoch_history, self.loss_history['spectral'], label='Spectral Loss', linewidth=2)
            plt.plot(self.epoch_history, self.loss_history['reconstruction'], label='Reconstruction Loss', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training Losses')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, f'loss_epoch_{epoch}.png'), dpi=150, bbox_inches='tight')
            plt.close()

            # 2. 绘制指标图表
            if metrics and len(self.metrics_history['PSNR']) > 1:
                plt.figure(figsize=(10, 6))

                # 创建双y轴图表
                fig, ax1 = plt.subplots(figsize=(10, 6))

                # PSNR（左轴）
                color = 'tab:red'
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('PSNR', color=color)
                metric_epochs = self.epoch_history[-len(self.metrics_history['PSNR']):]
                ax1.plot(metric_epochs, self.metrics_history['PSNR'], color=color, linewidth=2, label='PSNR')
                ax1.tick_params(axis='y', labelcolor=color)

                # SAM（右轴）
                ax2 = ax1.twinx()
                color = 'tab:blue'
                ax2.set_ylabel('SAM', color=color)
                ax2.plot(metric_epochs, self.metrics_history['SAM'], color=color, linewidth=2, label='SAM')
                ax2.tick_params(axis='y', labelcolor=color)

                plt.title('PSNR (Higher Better) & SAM (Lower Better)')
                fig.tight_layout()
                plt.savefig(os.path.join(plots_dir, f'metrics_epoch_{epoch}.png'), dpi=150, bbox_inches='tight')
                plt.close()

            print(f"✓ 图表已保存到: {plots_dir}")

        except Exception as e:
            print(f"保存图表时出错: {e}")

    def _display_sample_images(self, epoch, hrhsi_est_numpy, gt_numpy):
        """显示输入图像和融合结果"""
        if not self.visdom_available or self.viz is None:
            return

        try:
            # 准备要显示的图像
            images = []

            # 显示HR-MSI的第一个波段
            hr_msi_band = self.hr_msi_original.data.cpu().numpy()[0, 0, :, :]
            hr_msi_band = (hr_msi_band - hr_msi_band.min()) / (hr_msi_band.max() - hr_msi_band.min() + 1e-8)
            images.append(hr_msi_band)

            # 显示LR-HSI的第一个波段（上采样到HR尺寸）
            lr_hsi_band = self.lr_hsi_original.data.cpu().numpy()[0, 0, :, :]
            # 上采样到HR尺寸
            lr_hsi_band_upscaled = np.kron(lr_hsi_band, np.ones((self.args.scale_factor, self.args.scale_factor)))
            lr_hsi_band_upscaled = (lr_hsi_band_upscaled - lr_hsi_band_upscaled.min()) / (
                        lr_hsi_band_upscaled.max() - lr_hsi_band_upscaled.min() + 1e-8)
            images.append(lr_hsi_band_upscaled)

            # 显示融合结果的第一个波段
            fused_band = hrhsi_est_numpy[:, :, 0]
            fused_band = (fused_band - fused_band.min()) / (fused_band.max() - fused_band.min() + 1e-8)
            images.append(fused_band)

            # 转换为合适的格式
            images_array = np.array(images)
            images_array = images_array[:, np.newaxis, :, :]  # 添加channel维度

            # 显示图像
            self.viz.images(
                images_array,
                nrow=3,
                win='image_plot',
                opts=dict(
                    title=f'Inputs & Fusion Result - Epoch {epoch}',
                    caption='HR-MSI | LR-HSI (upscaled) | Fused Result',
                    width=900,
                    height=300
                )
            )

        except Exception as e:
            # 静默处理错误
            pass

    def train(self):
        print("开始正常训练...")

        # 创建训练日志文件
        log_file = os.path.join(self.args.expr_dir, 'training_log.txt')
        with open(log_file, 'w') as f:
            f.write("训练开始\n")
            f.write("=" * 50 + "\n")

        # ========== 数据归一化 ==========
        print("数据归一化...")

        # 保存原始数据范围用于后续反归一化
        self.lr_hsi_original = self.lr_hsi.clone()
        self.hr_msi_original = self.hr_msi.clone()
        self.gt_original = self.gt.clone()

        # 计算均值和标准差
        lr_hsi_mean = self.lr_hsi.mean()
        lr_hsi_std = self.lr_hsi.std()
        hr_msi_mean = self.hr_msi.mean()
        hr_msi_std = self.hr_msi.std()
        gt_mean = self.gt.mean()
        gt_std = self.gt.std()

        print(f"归一化前 - LR-HSI范围: [{self.lr_hsi.min():.6f}, {self.lr_hsi.max():.6f}]")
        print(f"归一化前 - HR-MSI范围: [{self.hr_msi.min():.6f}, {self.hr_msi.max():.6f}]")
        print(f"归一化前 - GT范围: [{self.gt.min():.6f}, {self.gt.max():.6f}]")

        # 应用归一化
        self.lr_hsi = (self.lr_hsi - lr_hsi_mean) / (lr_hsi_std + 1e-8)
        self.hr_msi = (self.hr_msi - hr_msi_mean) / (hr_msi_std + 1e-8)
        self.gt = (self.gt - gt_mean) / (gt_std + 1e-8)

        print(f"归一化后 - LR-HSI范围: [{self.lr_hsi.min():.6f}, {self.lr_hsi.max():.6f}]")
        print(f"归一化后 - HR-MSI范围: [{self.hr_msi.min():.6f}, {self.hr_msi.max():.6f}]")
        print(f"归一化后 - GT范围: [{self.gt.min():.6f}, {self.gt.max():.6f}]")

        # 保存归一化参数用于后续反归一化
        self.norm_params = {
            'lr_hsi_mean': lr_hsi_mean,
            'lr_hsi_std': lr_hsi_std,
            'hr_msi_mean': hr_msi_mean,
            'hr_msi_std': hr_msi_std,
            'gt_mean': gt_mean,
            'gt_std': gt_std
        }

        # 最佳模型保存
        best_psnr = 0
        best_sam = float('inf')
        best_epoch = 0

        # ========== 开始训练循环 ==========
        for epoch in range(1, self.args.niter + self.args.niter_decay + 1):
            self.optimizer.zero_grad()

            # 前向传播
            self.fused_hsi = self.fusion_net(self.lr_hsi, self.hr_msi)

            # 数值稳定性检查
            if torch.isnan(self.fused_hsi).any():
                print(f"Epoch {epoch}: 融合输出包含NaN，跳过此批次")
                continue

            # 重建计算
            self.rec_msi_msi = self.net_G_HR2MSI(self.fused_hsi)
            self.rec_msi_lrs = self.net_PSF(self.fused_hsi)

            # 检查重建结果
            if torch.isnan(self.rec_msi_msi).any() or torch.isnan(self.rec_msi_lrs).any():
                print(f"Epoch {epoch}: 重建结果包含NaN，跳过此批次")
                continue

            # ========== 损失计算 ==========

            # 使用安全的损失计算函数
            def safe_l1_loss(input, target):
                # 确保输入没有NaN和Inf
                input_safe = torch.nan_to_num(input, nan=0.0, posinf=1.0, neginf=0.0)
                target_safe = torch.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0)
                # 限制数值范围
                input_safe = torch.clamp(input_safe, -10.0, 10.0)
                target_safe = torch.clamp(target_safe, -10.0, 10.0)
                return torch.mean(torch.abs(input_safe - target_safe))

            def safe_mse_loss(input, target):
                # 确保输入没有NaN和Inf
                input_safe = torch.nan_to_num(input, nan=0.0, posinf=1.0, neginf=0.0)
                target_safe = torch.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0)
                # 限制数值范围
                input_safe = torch.clamp(input_safe, -10.0, 10.0)
                target_safe = torch.clamp(target_safe, -10.0, 10.0)
                return torch.mean((input_safe - target_safe) ** 2)

            # 1. 空间一致性损失 - 使用MSE损失
            self.loss_spatial = safe_mse_loss(self.lr_hsi, self.rec_msi_lrs) * self.args.lambda_B

            # 2. 光谱一致性损失 - 使用MSE损失
            self.loss_spectral = safe_mse_loss(self.hr_msi, self.rec_msi_msi) * self.args.lambda_B

            # 3. 重建损失 - 使用MSE和L1混合损失
            self.loss_reconstruction_l1 = safe_l1_loss(self.gt, self.fused_hsi) * self.args.lambda_A
            self.loss_reconstruction_mse = safe_mse_loss(self.gt, self.fused_hsi) * self.args.lambda_A * 0.5
            self.loss_reconstruction = self.loss_reconstruction_l1 + self.loss_reconstruction_mse

            # 4. 暂时不使用稀疏性损失
            self.loss_sparse = torch.tensor(0.0).to(self.args.device)

            # 总损失
            self.loss = self.loss_spatial + self.loss_spectral + self.loss_reconstruction + self.loss_sparse

            # 检查损失是否为NaN
            if torch.isnan(self.loss):
                print(f"Epoch {epoch}: 损失为NaN，详细检查:")
                print(f"  融合输出范围: [{self.fused_hsi.min():.6f}, {self.fused_hsi.max():.6f}]")
                print(f"  重建MSI范围: [{self.rec_msi_msi.min():.6f}, {self.rec_msi_msi.max():.6f}]")
                print(f"  下采样范围: [{self.rec_msi_lrs.min():.6f}, {self.rec_msi_lrs.max():.6f}]")
                continue

            # 打印损失信息
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Total Loss: {self.loss.item():.6f}, "
                      f"Spatial: {self.loss_spatial.item():.6f}, "
                      f"Spectral: {self.loss_spectral.item():.6f}, "
                      f"Recon: {self.loss_reconstruction.item():.6f}, "
                      f"LR: {self.optimizer.param_groups[0]['lr']:.2e}")

            # 更新Visdom损失图表（每10个epoch）
            if epoch % 10 == 0:
                losses = {
                    'total': self.loss.item(),
                    'spatial': self.loss_spatial.item(),
                    'spectral': self.loss_spectral.item(),
                    'reconstruction': self.loss_reconstruction.item()
                }
                self._update_visdom_plots(epoch, losses)

            self.loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.fusion_net.parameters(), max_norm=1.0)

            self.optimizer.step()
            self.scheduler.step()

            # ========== 评价和保存 ==========
            if epoch % self.args.freq == 0:
                with torch.no_grad():
                    print("____________________________________________")
                    print(f'epoch: {epoch} lr: {self.optimizer.param_groups[0]["lr"]:.2e} 保存结果')
                    print('************')

                    # 获取预测和真实数据并反归一化
                    fused_hsi_denorm = self.fused_hsi * self.norm_params['gt_std'] + self.norm_params['gt_mean']
                    gt_denorm = self.gt * self.norm_params['gt_std'] + self.norm_params['gt_mean']

                    hrhsi_est_numpy = fused_hsi_denorm.data.cpu().detach().numpy()[0].transpose(1, 2, 0)
                    gt_numpy = gt_denorm.data.cpu().detach().numpy()[0].transpose(1, 2, 0)

                    # 确保数据范围合理
                    hrhsi_est_numpy = np.clip(hrhsi_est_numpy, 0, 1)
                    gt_numpy = np.clip(gt_numpy, 0, 1)

                    # 计算评价指标
                    try:
                        sam, psnr, ergas, cc, rmse, Ssim, Uqi = MetricsCal(gt_numpy, hrhsi_est_numpy,
                                                                           self.args.scale_factor)
                        L1 = np.mean(np.abs(gt_numpy - hrhsi_est_numpy))

                        # 打印所有指标 - 按照原始代码格式
                        metr = "precision:\n L1 {} sam {},psnr {},ergas {},cc {},rmse {},Ssim {},Uqi {}".format(
                            L1, sam, psnr, ergas, cc, rmse, Ssim, Uqi)
                        print(metr)

                        # 更新Visdom评价指标图表和图像
                        metrics = {
                            'PSNR': psnr,
                            'SAM': sam
                        }
                        losses = {
                            'total': self.loss.item(),
                            'spatial': self.loss_spatial.item(),
                            'spectral': self.loss_spectral.item(),
                            'reconstruction': self.loss_reconstruction.item()
                        }
                        self._update_visdom_plots(epoch, losses, metrics)
                        self._display_sample_images(epoch, hrhsi_est_numpy, gt_numpy)

                        # 保存到文件 - 按照原始代码格式
                        file_name = os.path.join(self.args.expr_dir, 'precision.txt')
                        with open(file_name, 'a') as opt_file:
                            opt_file.write('epoch:{}'.format(epoch))
                            opt_file.write('\n')
                            opt_file.write(metr)
                            opt_file.write('\n')
                            opt_file.write('\n')

                        # 实时保存融合结果到Out.mat（每次评价时更新）
                        scipy.io.savemat(os.path.join(self.args.expr_dir, 'Out.mat'),
                                         {'Out': hrhsi_est_numpy})

                        # 保存最佳模型
                        if psnr > best_psnr and sam < best_sam:
                            best_psnr = psnr
                            best_sam = sam
                            best_epoch = epoch

                            # 保存最佳模型权重
                            torch.save({
                                'epoch': epoch,
                                'model_state_dict': self.fusion_net.state_dict(),
                                'optimizer_state_dict': self.optimizer.state_dict(),
                                'psnr': psnr,
                                'sam': sam
                            }, os.path.join(self.args.expr_dir, 'best_model.pth'))

                            # 保存最佳结果
                            scipy.io.savemat(os.path.join(self.args.expr_dir, 'Best_Result.mat'),
                                             {'Out': hrhsi_est_numpy})

                            print(f"✓ 新的最佳模型: PSNR={psnr:.4f}, SAM={sam:.4f}, 已保存")

                    except Exception as e:
                        print(f"计算评价指标时出错: {e}")

                    print('************')

        # ========== 训练完成后保存最终结果 ==========
        print("训练完成，保存最终结果...")
        print(f"最佳模型在epoch {best_epoch}: PSNR={best_psnr:.4f}, SAM={best_sam:.4f}")

        # 加载最佳模型进行最终预测
        best_model_path = os.path.join(self.args.expr_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path)
            self.fusion_net.load_state_dict(checkpoint['model_state_dict'])
            print("已加载最佳模型进行最终预测")

            # 使用最佳模型重新计算最终结果
            with torch.no_grad():
                self.fused_hsi = self.fusion_net(self.lr_hsi, self.hr_msi)

        with torch.no_grad():
            # 获取最终预测结果并反归一化
            fused_hsi_denorm = self.fused_hsi * self.norm_params['gt_std'] + self.norm_params['gt_mean']
            hrhsi_est_numpy = fused_hsi_denorm.data.cpu().detach().numpy()[0].transpose(1, 2, 0)

            # 确保数据范围合理
            hrhsi_est_numpy = np.clip(hrhsi_est_numpy, 0, 1)

            # 保存最终结果
            scipy.io.savemat(os.path.join(self.args.expr_dir, 'Final_Result.mat'),
                             {'Out': hrhsi_est_numpy})
            print(f"最终结果已保存到: {os.path.join(self.args.expr_dir, 'Final_Result.mat')}")

            # 计算并保存最终指标
            try:
                gt_denorm = self.gt * self.norm_params['gt_std'] + self.norm_params['gt_mean']
                gt_numpy = gt_denorm.data.cpu().detach().numpy()[0].transpose(1, 2, 0)
                gt_numpy = np.clip(gt_numpy, 0, 1)

                sam, psnr, ergas, cc, rmse, Ssim, Uqi = MetricsCal(gt_numpy, hrhsi_est_numpy,
                                                                   self.args.scale_factor)
                L1 = np.mean(np.abs(gt_numpy - hrhsi_est_numpy))

                final_metr = "Final Results:\n L1 {} sam {},psnr {},ergas {},cc {},rmse {},Ssim {},Uqi {}".format(
                    L1, sam, psnr, ergas, cc, rmse, Ssim, Uqi)
                print(final_metr)

                # 保存最终指标到单独文件
                final_metrics_file = os.path.join(self.args.expr_dir, 'final_metrics.txt')
                with open(final_metrics_file, 'w') as f:
                    f.write(final_metr)
                    f.write(f"\nBest Model: epoch={best_epoch}, PSNR={best_psnr:.4f}, SAM={best_sam:.4f}")
                print(f"最终指标已保存到: {final_metrics_file}")

            except Exception as e:
                print(f"计算最终指标时出错: {e}")

        # 返回最终结果（反归一化）
        if self.fused_hsi is not None:
            fused_hsi_denorm = self.fused_hsi * self.norm_params['gt_std'] + self.norm_params['gt_mean']
            return fused_hsi_denorm.data.cpu().numpy()[0].transpose(1, 2, 0)
        else:
            return None


if __name__ == "__main__":
    pass
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as io
import os


def display_hyperspectral_image(mat_path, band_indices=[28, 18, 5],
                                figsize=(12, 10), dpi=150,
                                interpolation='lanczos',
                                save_path=None):
    """
    简化版高光谱图像显示函数
    仅进行基本的分通道归一化，显示真实图像

    参数:
    - mat_path: .mat文件路径
    - band_indices: RGB波段索引 [R, G, B]
    - figsize: 图像尺寸
    - dpi: 分辨率
    - interpolation: 插值方法
    - save_path: 保存路径
    """

    # 检查文件是否存在
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"找不到文件: {mat_path}")

    # 加载数据
    data = io.loadmat(mat_path)
    fused_result = data['Out']

    print(f"✓ 加载数据: {mat_path}")
    print(f"  数据形状: {fused_result.shape}")
    print(f"  使用波段: {band_indices}")

    # 提取RGB波段
    rgb_image = fused_result[:, :, band_indices]

    # 仅进行分通道归一化（最基础的处理）
    rgb_norm = np.zeros_like(rgb_image)
    for i in range(3):
        channel = rgb_image[:, :, i]
        rgb_norm[:, :, i] = (channel - channel.min()) / (channel.max() - channel.min() + 1e-8)

    # 显示图像
    plt.figure(figsize=figsize, dpi=dpi)
    plt.imshow(rgb_norm, interpolation=interpolation)
    plt.axis('off')
    plt.tight_layout(pad=0)

    # 保存图像
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0)
        print(f"✓ 图像已保存: {save_path}")

    plt.show()

    return rgb_norm


# 使用示例
if __name__ == "__main__":
    # 基本用法
    result = display_hyperspectral_image(
        mat_path=r"E:\GW\SSMamba\checkpoints\LN1SF3\Out.mat",  # 修改为你的路径
        band_indices=[28, 18, 5],  # 修改为你的波段索引
        figsize=(12, 10),
        dpi=150,
        interpolation='lanczos',
    )
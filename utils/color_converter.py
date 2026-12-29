import torch
import torch.nn as nn


class ColorSpaceConverter(nn.Module):
    """
    基于固定公式的 RGB <-> YCbCr 转换：
    Y  = 0.299*R + 0.587*G + 0.114*B
    Cb = 0.564*(B - Y) + 0.5
    Cr = 0.713*(R - Y) + 0.5
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def rgb2ycbcr(rgb):
        """
        rgb: (B,3,H,W), value range [0,1]
        return: ycbcr (B,3,H,W), Y/Cb/Cr in [0,1]
        """
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 0.564 * (b - y) + 0.5
        cr = 0.713 * (r - y) + 0.5

        return torch.cat([y, cb, cr], dim=1)

    @staticmethod
    def ycbcr2rgb(ycbcr):
        """
        ycbcr: (B,3,H,W), Y/Cb/Cr in [0,1]
        return: rgb (B,3,H,W), RGB in [0,1]
        """
        y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2], ycbcr[:, 2:3]
        r = y + 1.402 * (cr - 0.5)
        g = y - 0.344 * (cb - 0.5) - 0.714 * (cr - 0.5)
        b = y + 1.772 * (cb - 0.5)

        return torch.cat([r, g, b], dim=1)

    @staticmethod
    def rgb2gray(x):
        if x.shape[1] == 1:
            return x
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

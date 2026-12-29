import os
from torch.utils.data import Dataset
from PIL import Image
import random
from torchvision.transforms import functional as F
from torchvision import transforms as T


class RandomFlipPair(object):
    """
    对成对图像（vis, ir）应用随机水平翻转和/或随机垂直翻转
    """

    def __init__(self, horizontal_prob=0.5, vertical_prob=0.5):
        """
        Args:
            horizontal_prob (float): 水平翻转的概率，默认0.5
            vertical_prob (float):   垂直翻转的概率，默认0.5
        """
        self.horizontal_prob = horizontal_prob
        self.vertical_prob = vertical_prob

    def __call__(self, vis, ir):
        # 水平翻转：复用 RandomHorizontalFlip 的核心决策方式
        if random.random() < self.horizontal_prob:
            vis = F.hflip(vis)
            ir = F.hflip(ir)
        # 垂直翻转：复用 RandomVerticalFlip 的核心决策方式
        if random.random() < self.vertical_prob:
            vis = F.vflip(vis)
            ir = F.vflip(ir)
        return vis, ir


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, vi, ir):
        for t in self.transforms:
            vi, ir = t(vi, ir)
        return vi, ir


class ToTensor(object):
    def __call__(self, vi, ir):
        vi = F.to_tensor(vi)
        ir = F.to_tensor(ir)

        return vi, ir


class Resize_16(object):
    def __init__(self):
        pass

    def __call__(self, vis, ir):
        width, height = vis.size
        new_width = (width // 16) * 16
        new_height = (height // 16) * 16

        vis = F.resize(vis, (new_height, new_width))
        ir = F.resize(ir, (new_height, new_width),
                      interpolation=T.InterpolationMode.NEAREST)

        return vis, ir


class Resize_32(object):
    def __init__(self):
        pass

    def __call__(self, vis, ir):
        width, height = vis.size
        new_width = (width // 32) * 32
        new_height = (height // 32) * 32

        vis = F.resize(vis, (new_height, new_width))
        ir = F.resize(ir, (new_height, new_width),
                      interpolation=T.InterpolationMode.NEAREST)

        return vis, ir


class Resize(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, vis, ir):
        vis = F.resize(vis, self.size)
        ir = F.resize(ir, self.size)
        return vis, ir


class RandomCropPair(object):
    def __init__(self, size):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size

    def __call__(self, vis, ir):
        i, j, h, w = T.RandomCrop.get_params(vis, output_size=self.size)
        vis = F.crop(vis, i, j, h, w)
        ir = F.crop(ir, i, j, h, w)
        return vis, ir


class ImagePairDataset(Dataset):
    """加载成对的可见光(vi)与红外(ir)图像，不含文本"""

    def __init__(self, dataroot, dataname, phase='train', transform=None):
        """
        dataroot  : 数据集根目录，例如 './dataset'
        dataroot  : 数据集名称，例如 'MSRS'
        phase : 'train' 或 'val'，对应 dataroot/train/dataname, dataroot/test/dataname
                若为 None，则直接使用 root/vi, root/ir
        transform : 针对 (vi, ir) 的转换，如前面定义的 Compose
        """
        if phase is not None:
            vi_dir = os.path.join(dataroot, phase, dataname, 'vi')
            ir_dir = os.path.join(dataroot, phase, dataname, 'ir')
        else:
            vi_dir = os.path.join(dataroot, phase, dataname, 'vi')
            ir_dir = os.path.join(dataroot, phase, dataname, 'ir')

        self.vi_dir = vi_dir
        self.ir_dir = ir_dir

        # 支持的图像格式
        img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        self.vi_paths = sorted([
            os.path.join(vi_dir, f) for f in os.listdir(vi_dir)
            if os.path.splitext(f)[1].lower() in img_exts
        ])
        self.ir_paths = sorted([
            os.path.join(ir_dir, f) for f in os.listdir(ir_dir)
            if os.path.splitext(f)[1].lower() in img_exts
        ])

        assert len(self.vi_paths) == len(self.ir_paths), \
            f"图像数量不一致: vi {len(self.vi_paths)}, ir {len(self.ir_paths)}"

        # 验证文件名对应（按排序应一致）
        for vp, ip in zip(self.vi_paths, self.ir_paths):
            assert os.path.splitext(os.path.basename(vp))[0] == \
                os.path.splitext(os.path.basename(ip))[0], \
                f"文件名不匹配: {vp} vs {ip}"

        self.transform = transform

    def __len__(self):
        return len(self.vi_paths)

    def __getitem__(self, idx):
        vi_img = Image.open(self.vi_paths[idx]).convert('RGB')
        ir_img = Image.open(self.ir_paths[idx]).convert('L')

        if self.transform:
            vi_img, ir_img = self.transform(vi_img, ir_img)

        # 返回图像对和文件名（保留扩展名，保存结果时沿用源图格式）
        name = os.path.basename(self.vi_paths[idx])
        return vi_img, ir_img, name


class ImagePairFeatureDataset(ImagePairDataset):
    """加载图像对"""

    def __init__(self, dataroot, dataname, phase='train', transform=None):
        super().__init__(dataroot, dataname, phase, transform)
        self.phase = phase
        self.dataname = dataname

    def __getitem__(self, idx):
        vi_img, ir_img, name = super().__getitem__(idx)
        return vi_img, ir_img, name


# class LowLightDataset(Dataset):
#     """
#     加载成对的低光照与正常光照图像
#     """

#     def __init__(self, root, dataname, phase='train', low_dir='low', normal_dir='high', transform=None):
#         """
#         Args:
#             root (str): 数据集根目录 (如 './dataset/LOL')
#             phase (str): 'train' 或 'test'
#             low_dir (str): 低光照图像所在子目录名
#             normal_dir (str): 正常光照图像所在子目录名
#             transform: 针对 的转换组合，可直接复用已有的 Compose
#         """
#         low_path = os.path.join(root, phase, dataname, low_dir)
#         normal_path = os.path.join(root, phase, dataname, normal_dir)

#         assert os.path.exists(low_path), f"路径不存在: {low_path}"
#         assert os.path.exists(normal_path), f"路径不存在: {normal_path}"

#         # 支持的图像格式
#         img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
#         self.low_paths = sorted([
#             os.path.join(low_path, f) for f in os.listdir(low_path)
#             if os.path.splitext(f)[1].lower() in img_exts
#         ])
#         self.normal_paths = sorted([
#             os.path.join(normal_path, f) for f in os.listdir(normal_path)
#             if os.path.splitext(f)[1].lower() in img_exts
#         ])

#         assert len(self.low_paths) == len(self.normal_paths), \
#             f"图像数量不一致: low {len(self.low_paths)}, normal {len(self.normal_paths)}"

#         # 验证文件名对应
#         for lp, hp in zip(self.low_paths, self.normal_paths):
#             assert os.path.splitext(os.path.basename(lp))[0] == \
#                 os.path.splitext(os.path.basename(hp))[0], \
#                 f"文件名不匹配: {lp} vs {hp}"

#         self.transform = transform

#     def __len__(self):
#         return len(self.low_paths)

#     def __getitem__(self, idx):
#         low_img = Image.open(self.low_paths[idx]).convert('RGB')
#         normal_img = Image.open(self.normal_paths[idx]).convert('RGB')

#         if self.transform:
#             # 复用现有的成对图像 transform 逻辑
#             low_img, normal_img = self.transform(low_img, normal_img)

#         name = os.path.splitext(os.path.basename(self.low_paths[idx]))[0]
#         return low_img, normal_img, name

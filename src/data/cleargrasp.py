"""
ClearGrasp Dataset Helper
"""

import os
import numpy as np
import json
import random
from . import BaseDataset
import OpenEXR
import Imath
from PIL import Image
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import cv2
# import matplotlib.pyplot as plt
# import cv2

def exr_loader(EXR_PATH, ndim=1):
    """
    Loads a .exr file as a numpy array (improved version based on official ClearGrasp)
    
    Args:
        EXR_PATH: path to the exr file
        ndim: number of channels that should be in returned array. Valid values are 1 and 3.
              if ndim=1, only the 'R' channel is taken from exr file
              if ndim=3, the 'R', 'G' and 'B' channels are taken from exr file
    Returns:
        numpy.ndarray (dtype=np.float32): If ndim=1, shape is (height x width)
                                          If ndim=3, shape is (3 x height x width)
    """
    try:
        exr_file = OpenEXR.InputFile(EXR_PATH)
        cm_dw = exr_file.header()['dataWindow']
        size = (cm_dw.max.x - cm_dw.min.x + 1, cm_dw.max.y - cm_dw.min.y + 1)

        pt = Imath.PixelType(Imath.PixelType.FLOAT)

        if ndim == 3:
            # Read channels individually
            allchannels = []
            for c in ['R', 'G', 'B']:
                # Transform data to numpy with bounds checking
                channel_data = exr_file.channel(c, pt)
                expected_size = size[0] * size[1] * 4  # 4 bytes per float32
                if len(channel_data) != expected_size:
                    raise ValueError(f"Channel {c} data size mismatch: got {len(channel_data)}, expected {expected_size}")
                
                channel = np.frombuffer(channel_data, dtype=np.float32)
                if len(channel) != size[0] * size[1]:
                    raise ValueError(f"Channel {c} array size mismatch after frombuffer")
                
                channel = channel.reshape((size[1], size[0]))
                allchannels.append(channel)

            exr_arr = np.array(allchannels).transpose((0, 1, 2))
            return exr_arr

        if ndim == 1:
            channel_data = exr_file.channel('R', pt)
            expected_size = size[0] * size[1] * 4  # 4 bytes per float32
            if len(channel_data) != expected_size:
                raise ValueError(f"Channel R data size mismatch: got {len(channel_data)}, expected {expected_size}")
            
            channel = np.frombuffer(channel_data, dtype=np.float32)
            if len(channel) != size[0] * size[1]:
                raise ValueError(f"Channel R array size mismatch after frombuffer")
            
            channel = channel.reshape((size[1], size[0]))  # Numpy arrays are (row, col)
            exr_arr = np.array(channel)
            return exr_arr
    except Exception as e:
        print(f"Error loading EXR file {EXR_PATH}: {e}")
        # Return a safe fallback array
        return np.zeros((480, 640), dtype=np.float32)

def exr_saver(EXR_PATH, ndarr, ndim=3):
    '''Saves a numpy array as an EXR file with HALF precision (float16)
    Args:
        EXR_PATH (str): The path to which file will be saved
        ndarr (ndarray): A numpy array containing img data
        ndim (int): The num of dimensions in the saved exr image, either 3 or 1.
                        If ndim = 3, ndarr should be of shape (height, width) or (3 x height x width),
                        If ndim = 1, ndarr should be of shape (height, width)
    Returns:
        None
    '''
    if ndim == 3:
        if len(ndarr.shape) == 2:
            ndarr = np.stack((ndarr, ndarr, ndarr), axis=0)

        if ndarr.shape[0] != 3 or len(ndarr.shape) != 3:
            raise ValueError(
                'The shape of the tensor should be (3 x height x width) for ndim = 3. Given shape is {}'.format(
                    ndarr.shape))

        Rs = ndarr[0, :, :].astype(np.float16).tobytes()
        Gs = ndarr[1, :, :].astype(np.float16).tobytes()
        Bs = ndarr[2, :, :].astype(np.float16).tobytes()

        HEADER = OpenEXR.Header(ndarr.shape[2], ndarr.shape[1])
        half_chan = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
        HEADER['channels'] = dict([(c, half_chan) for c in "RGB"])

        out = OpenEXR.OutputFile(EXR_PATH, HEADER)
        out.writePixels({'R': Rs, 'G': Gs, 'B': Bs})
        out.close()
    elif ndim == 1:
        if len(ndarr.shape) != 2:
            raise ValueError(('The shape of the tensor should be (height x width) for ndim = 1. ' +
                              'Given shape is {}'.format(ndarr.shape)))

        Rs = ndarr[:, :].astype(np.float16).tobytes()

        HEADER = OpenEXR.Header(ndarr.shape[1], ndarr.shape[0])
        half_chan = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
        HEADER['channels'] = dict([(c, half_chan) for c in "R"])

        out = OpenEXR.OutputFile(EXR_PATH, HEADER)
        out.writePixels({'R': Rs})
        out.close()

class CLEARGRASP(BaseDataset):
    def __init__(self, args, mode):
        super(CLEARGRASP, self).__init__(args, mode)
        
        self.args = args
        self.mode = mode
        
        if mode not in ['train', 'val', 'test']:
            raise NotImplementedError

        self.height = 144
        self.width = 256

        self.augment = self.args.augment
        self.augment = False
        
        self.use_weighted_fusion = getattr(args, 'use_weighted_fusion', False)
        self.fusion_alpha = getattr(args, 'fusion_alpha', 0.75)
        self.depth_normalization = getattr(args, 'depth_normalization', 'minmax')

        self.alpha_range = getattr(args, 'alpha_range', [0.6, 0.9])
        
        self.use_transparent_mask = getattr(args, 'use_transparent_mask', False)
        self.transparent_mask_threshold = getattr(args, 'transparent_mask_threshold', 0.5)
        
        
        with open(self.args.split_json) as json_file:
            json_data = json.load(json_file)
            self.sample_list = json_data[mode]

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        rgb, depth, gt, init_depth = self._load_data(idx)

        transparent_mask = self._load_transparent_mask(idx)

        rgb = cv2.resize(np.array(rgb), (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        rgb = Image.fromarray(rgb)
        
        depth_array = cv2.resize(depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        depth_array[np.isnan(depth_array)] = 0
        depth_array[np.isinf(depth_array)] = 0
        depth = Image.fromarray(depth_array.astype('float32'), mode='F')
        
        gt_array = cv2.resize(gt, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        gt_array[np.isnan(gt_array)] = 0
        gt_array[np.isinf(gt_array)] = 0
        gt = Image.fromarray(gt_array.astype('float32'), mode='F')
        
        
        if transparent_mask is not None:
            mask_array = np.array(transparent_mask, dtype=np.uint8)
            mask_array = cv2.resize(mask_array, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
            transparent_mask = Image.fromarray(mask_array, mode='L')

        if self.augment and self.mode == 'train':
            flip = np.random.uniform(0.0, 1.0)
            if flip > 0.5:
                rgb = TF.hflip(rgb)
                depth = TF.hflip(depth)
                gt = TF.hflip(gt)
                if init_depth is not None:
                    init_depth = TF.hflip(init_depth)
                if transparent_mask is not None:
                    transparent_mask = TF.hflip(transparent_mask)
                # normals = TF.hflip(normals)
            
            rgb = TF.to_tensor(rgb)
            rgb = TF.normalize(rgb, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), inplace=True)
            depth = TF.to_tensor(np.array(depth))
            gt = TF.to_tensor(np.array(gt))
            if init_depth is not None:
                init_depth = TF.to_tensor(np.array(init_depth))
            if transparent_mask is not None:
                transparent_mask = TF.to_tensor(np.array(transparent_mask))
        # Convert to tensors
        else :

            rgb = TF.to_tensor(rgb)
            rgb = TF.normalize(rgb, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), inplace=True)
            depth = TF.to_tensor(np.array(depth))
            gt = TF.to_tensor(np.array(gt))
            if init_depth is not None:
                init_depth = TF.to_tensor(np.array(init_depth))
            if transparent_mask is not None:
                transparent_mask = TF.to_tensor(np.array(transparent_mask))

        if transparent_mask is not None and self.use_transparent_mask:
            gt_mask = self.apply_transparent_mask(gt, transparent_mask)
            depth_maskd = self.apply_transparent_mask(depth, transparent_mask)
        else:
            gt_mask = gt
            depth_maskd = depth

        dep_sp_mask = self.get_sparse_depth(depth_maskd, self.args.num_sample)


        depth_mask = (dep_sp_mask > 0)
        depth_maps = []

        for i in range(dep_sp_mask.shape[0]):
            sparse_map = dep_sp_mask[i:i+1]  # Keep batch dimension
            depth_map = sparse_map.cpu().numpy().astype(np.float32)
            depth_maps.append(depth_map[0])  # Remove batch dimension
            
        # Stack and convert to tensor efficiently
        depth_maps = np.stack(depth_maps, axis=0)
        
        # Clear intermediate tensors to free memory
        del dep_sp_mask
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        if init_depth is not None and self.use_weighted_fusion:
            init_depth_norm = self.normalize_init_depth(init_depth)
            rgb_fused = self.weighted_fusion(rgb, init_depth_norm)
            # rgb_fused = rgb
            rgb_fused = self.apply_transparent_mask(rgb_fused, transparent_mask)
            output = {'rgb': rgb_fused, 'dep': depth_maskd, 'gt': gt_mask, 'depth_mask': depth_mask, 
                      'depth_map': depth_maps, 'init_depth': init_depth, 'transparent_mask': transparent_mask, 'gt_full': gt}
        else:
            output = {'rgb': rgb, 'dep': depth, 'gt': gt, 'depth_mask': depth_mask, 'depth_map': depth_maps, 'init_depth': init_depth, 'transparent_mask': transparent_mask}

        return output

    def _load_data(self, idx):
        path_rgb = os.path.join(self.args.dir_data, self.sample_list[idx]['rgb'])
        path_depth = os.path.join(self.args.dir_data, self.sample_list[idx]['depth'])
        path_gt = os.path.join(self.args.dir_data, self.sample_list[idx]['gt'])
        # path_normals = os.path.join(self.args.dir_data, self.sample_list[idx]['normals'])

        init_depth = None
        if 'init_depth' in self.sample_list[idx]:
            path_init_depth = os.path.join(self.args.dir_data, self.sample_list[idx]['init_depth'])
            if os.path.exists(path_init_depth):
                if path_init_depth.endswith('.exr'):
                    init_depth = exr_loader(path_init_depth)
                    init_depth = Image.fromarray(init_depth.astype('float32'), mode='F')
                else:
                    init_depth = Image.open(path_init_depth)

        rgb = Image.open(path_rgb)
        
        if path_depth.endswith('.exr'):
            depth = exr_loader(path_depth, ndim=1)
        else:
            depth = Image.open(path_depth)
            
        if path_gt.endswith('.exr'):
            gt = exr_loader(path_gt, ndim=1)
        else:
            gt = Image.open(path_gt)
        # normals = exr_loader(path_normals)
        # normals = Image.fromarray(normals.astype('float32'), mode='F')
    
        return rgb, depth, gt, init_depth

    def _load_transparent_mask(self, idx):
        """Load transparent object mask"""
        if 'mask' in self.sample_list[idx]:
            mask_path = os.path.join(self.args.dir_data, self.sample_list[idx]['mask'])
            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert('L')
                return mask
        return None


    def apply_transparent_mask(self, gt, transparent_mask):
        """Apply transparent mask to gt, setting non-transparent areas to 0"""
        if transparent_mask is None:
            return gt
            
        mask_binary = (transparent_mask > self.transparent_mask_threshold).float()
        
        gt_masked = gt * mask_binary
        
        return gt_masked

    def reconstruct_full_depth(self, pred_depth, init_depth, transparent_mask):
        """Post-processing: combine predicted transparent area depth with non-transparent areas from init_depth"""
        if transparent_mask is None or init_depth is None:
            return pred_depth
            
        mask_binary = (transparent_mask > self.transparent_mask_threshold).float()
        
        full_depth = mask_binary * pred_depth + (1 - mask_binary) * init_depth
        
        return full_depth

    def get_sparse_depth(self, dep, num_sample):
        channel, height, width = dep.shape

        assert channel == 1

        idx_nnz = torch.nonzero(dep.view(-1) > 0.0001, as_tuple=False)

        num_idx = len(idx_nnz)
        idx_sample = torch.randperm(num_idx)[:num_sample]

        idx_nnz = idx_nnz[idx_sample[:]]

        mask = torch.zeros((channel * height * width))
        mask[idx_nnz] = 1.0
        mask = mask.view((channel, height, width))

        dep_sp = dep * mask.type_as(dep)

        return dep_sp
    
    def normalize_init_depth(self, init_depth):
        """Normalize init depth to suitable range for fusion with RGB"""
        depth_min, depth_max = init_depth.min(), init_depth.max()
        if depth_max > depth_min:
            init_depth_norm = (init_depth - depth_min) / (depth_max - depth_min)
        else:
            init_depth_norm = torch.zeros_like(init_depth)
        
        return init_depth_norm
    
    def weighted_fusion(self, rgb, init_depth):
        """Fusion using configured alpha value"""
        init_depth_3ch = init_depth.repeat(3, 1, 1)
        fusion_input = self.fusion_alpha * rgb + (1 - self.fusion_alpha) * init_depth_3ch
        return fusion_input

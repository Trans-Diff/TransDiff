from . import BaseLoss
import torch


class Transdiff_DiffusionLoss(BaseLoss):
    def __init__(self, args):
        super(Transdiff_DiffusionLoss, self).__init__(args)

        self.loss_name = []

        for k, _ in self.loss_dict.items():
            self.loss_name.append(k)

    def compute(self, sample, output):
        loss_val = []

        for idx, loss_type in enumerate(self.loss_dict):
            loss = self.loss_dict[loss_type]
            loss_func = loss['func']
            if loss_func is None:
                continue

            pred = output['pred']
            gt = sample['gt']

            if loss_type in ['L1', 'L2', 'Sig']:
                # Apply transparent mask to predictions if enabled
                if ('transparent_mask' in sample and sample['transparent_mask'] is not None 
                    and hasattr(self.args, 'use_transparent_mask') and self.args.use_transparent_mask):
                    transparent_mask = sample['transparent_mask']
                    threshold = getattr(self.args, 'transparent_mask_threshold', 0.5)
                    mask_binary = (transparent_mask > threshold).float()
                    pred_masked = pred * mask_binary
                    loss_tmp = loss_func(pred_masked, gt)
                else:
                    loss_tmp = loss_func(pred, gt)
            elif loss_type in ['DDIM']: 
                loss_tmp = output['ddim_loss']
            elif loss_type in ['BIN']: 
                # Calculate bin losses
                loss_tmp = 0
                for key, value in output['bin_losses'].items():
                    loss_tmp = loss_tmp + value
            else:
                raise NotImplementedError

            loss_tmp = loss['weight'] * loss_tmp
            loss_val.append(loss_tmp)

        loss_val = torch.stack(loss_val)

        loss_sum = torch.sum(loss_val, dim=0, keepdim=True)

        loss_val = torch.cat((loss_val, loss_sum))
        loss_val = torch.unsqueeze(loss_val, dim=0).detach()

        return loss_sum, loss_val

import torch
import torch.nn as nn
import torch.nn.functional as F

from copy import deepcopy
from model.depth.midas_loss import MidasLoss

class Loss(nn.Module):

    def __init__(self, opt):
        super().__init__()
        self.opt = deepcopy(opt)
        self.occ_loss = nn.BCEWithLogitsLoss(reduction='none')
        self.midas_loss = MidasLoss(alpha=opt.training.depth_loss.grad_reg, 
                                    inverse_depth=opt.training.depth_loss.depth_inv, 
                                    shrink_mask=opt.training.depth_loss.mask_shrink)
    
    def shape_loss(self, pred_occ_raw, gt_sdf):
        assert len(pred_occ_raw.shape) == 2
        assert len(gt_sdf.shape) == 2
        # [B, N]
        gt_occ = (gt_sdf < 0).float()
        loss = self.occ_loss(pred_occ_raw, gt_occ)
        weight_mask = torch.ones_like(loss)
        thres = self.opt.training.shape_loss.impt_thres
        weight_mask[torch.abs(gt_sdf) < thres] = weight_mask[torch.abs(gt_sdf) < thres] * self.opt.training.shape_loss.impt_weight 
        loss = loss * weight_mask
        return loss.mean()

    def depth_loss(self, pred_depth, gt_depth, mask):
        assert len(pred_depth.shape) == len(gt_depth.shape) == len(mask.shape) == 4
        assert pred_depth.shape[1] == gt_depth.shape[1] == mask.shape[1] == 1
        loss = self.midas_loss(pred_depth, gt_depth, mask)
        return loss
    
    def intr_loss(self, seen_pred, seen_gt, mask):
        assert len(seen_pred.shape) == len(seen_gt.shape) == 3
        assert len(mask.shape) == 2
        # [B, HW]
        distance = torch.sum((seen_pred - seen_gt)**2, dim=-1)
        loss = (distance * mask).sum() / (mask.sum() + 1.e-8)
        return loss 
        
    def text_loss(self, logits, part_idx):
        """
        Input:
          logits: [B, N_points, N_parts]
          part_idx: [B, N_points]: indices of positive labels for each point
        Return:
          loss: scalar tensor
        """
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), part_idx.view(-1).long())
        return loss
        
    def part_loss(self, pred_embed, pos_embed, neg_embed):
        """
        Input: 
          ped_embed: [B, N_points, Text_embedding]
          pos_embed: [B, N_points, Text_embedding]
          neg_embed: [B, N_points, N_neg, Text_embedding]
        Return:
          loss: scalar tensor
        """
        pred_embed = pred_embed / pred_embed.norm(dim=-1, keepdim=True)
        pos_embed = pos_embed / pos_embed.norm(dim=-1, keepdim=True)
        neg_embed = neg_embed / neg_embed.norm(dim=-1, keepdim=True)
        
        pos_logits = torch.sum(pred_embed * pos_embed, dim=-1, keepdim=True)
        neg_logits = torch.sum(pred_embed * neg_embed, dim=-1)
        logits = torch.cat([pos_logits, neg_logits], dim=2)
        log_prob = F.log_softmax(logits, dim=2)
        print(log_prob.shape)
        loss = -log_prob[:,:,0].mean()
        print(loss)
        return loss
        
    def visual_loss(self, visual_pred, visual_embed, mask=None):
        """
        Input:
          visual_pred: [B, N_points, Visual_Embedding]
          visual_embed: [B, N_points, Visual_Embedding]
          mask: optional [B] bool -- True where this sample has real visual
                ground truth. Samples where False (e.g. PartNet, which has no
                visual_embeddings annotation -- see data/synthetic.py's
                get_ground_truth) are excluded instead of trained against the
                zero-placeholder embedding used to keep batching uniform.
        Returns:
          L2 Loss
        """
        if mask is not None:
            # default_collate may turn per-sample Python bools into an int64
            # tensor rather than bool -- indexing with int64 would silently
            # do integer selection instead of masking, so force the dtype.
            mask = mask.bool()
            if not mask.any():
                # whole batch lacks visual GT (e.g. an all-PartNet batch) --
                # zero loss that still participates in the graph so .backward()
                # stays valid, but contributes no gradient.
                return visual_pred.sum() * 0.0
            visual_pred = visual_pred[mask]
            visual_embed = visual_embed[mask]
        loss = F.mse_loss(visual_pred, visual_embed, reduction="mean")
        return loss
        
    def unsuper_loss(self, visual_pred, part_embed, point_embed):
        loss = point_embed * F.mse_loss(visual_pred, part_embed)
        return loss

    def eikonal_loss(self, sdf_grad):
        """
        Eikonal regularization: ||∇SDF||₂ = 1 everywhere.
        sdf_grad : [B, K, 3]  gradient of SDF w.r.t. input 3D coordinates
        """
        grad_norm = sdf_grad.norm(dim=-1)   # [B, K]
        return ((grad_norm - 1.0) ** 2).mean()

        


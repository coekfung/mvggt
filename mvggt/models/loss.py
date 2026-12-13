import math
from typing import *

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import __HIGH_QUALITY_DATASETS__, __MIDDLE_QUALITY_DATASETS__

from ..utils.alignment import align_points_scale
from ..utils.geometry import depth_edge, homogenize_points, se3_inverse

# ---------------------------------------------------------------------------
# Some functions from MoGe
# ---------------------------------------------------------------------------


def weighted_mean(
    x: torch.Tensor,
    w: torch.Tensor = None,
    dim: Union[int, torch.Size] = None,
    keepdim: bool = False,
    eps: float = 1e-7,
) -> torch.Tensor:
    if w is None:
        return x.mean(dim=dim, keepdim=keepdim)
    else:
        w = w.to(x.dtype)
        return (x * w).mean(dim=dim, keepdim=keepdim) / w.mean(
            dim=dim, keepdim=keepdim
        ).add(eps)


def _smooth(err: torch.FloatTensor, beta: float = 0.0) -> torch.FloatTensor:
    if beta == 0:
        return err
    else:
        return torch.where(err < beta, 0.5 * err.square() / beta, err - 0.5 * beta)


def angle_diff_vec3(v1: torch.Tensor, v2: torch.Tensor, eps: float = 1e-12):
    return torch.atan2(
        torch.cross(v1, v2, dim=-1).norm(dim=-1) + eps, (v1 * v2).sum(dim=-1)
    )


# ---------------------------------------------------------------------------
# PointLoss: Scale-invariant Local Pointmap
# ---------------------------------------------------------------------------


class PointLoss(nn.Module):
    def __init__(
        self, local_align_res=4096, train_conf=False, expected_dist_thresh=0.02
    ):
        super().__init__()
        self.local_align_res = local_align_res
        self.criteria_local = nn.L1Loss(reduction="none")

        self.train_conf = train_conf
        if self.train_conf:
            self.prepare_segformer()
            self.conf_loss_fn = torch.nn.BCEWithLogitsLoss()
            self.expected_dist_thresh = expected_dist_thresh

    def prepare_segformer(self):
        from mvggt.models.segformer.model import EncoderDecoder

        self.segformer = EncoderDecoder()
        self.segformer.load_state_dict(
            torch.load(
                "ckpts/segformer.b0.512x512.ade.160k.pth",
                map_location=torch.device("cpu"),
                weights_only=False,
            )["state_dict"]
        )
        self.segformer = self.segformer.cuda()

    def predict_sky_mask(self, imgs):
        with torch.no_grad():
            output = self.segformer.inference_(imgs)
            output = output == 2
        return output

    def prepare_ROE(self, pts, mask, target_size=4096):
        B, N, H, W, C = pts.shape
        output = []

        for i in range(B):
            valid_pts = pts[i][mask[i]]

            if valid_pts.shape[0] > 0:
                valid_pts = valid_pts.permute(1, 0).unsqueeze(0)  # (1, 3, N1)
                # NOTE: Is is important to use nearest interpolate. Linear interpolate will lead to unstable result!
                valid_pts = F.interpolate(
                    valid_pts, size=target_size, mode="nearest"
                )  # (1, 3, target_size)
                valid_pts = valid_pts.squeeze(0).permute(1, 0)  # (target_size, 3)
            else:
                valid_pts = torch.ones((target_size, C), device=valid_pts.device)

            output.append(valid_pts)

        return torch.stack(output, dim=0)

    def noraml_loss(self, points, gt_points, mask):
        not_edge = ~depth_edge(gt_points[..., 2], rtol=0.03)
        mask = torch.logical_and(mask, not_edge)

        leftup, rightup, leftdown, rightdown = (
            points[..., :-1, :-1, :],
            points[..., :-1, 1:, :],
            points[..., 1:, :-1, :],
            points[..., 1:, 1:, :],
        )
        upxleft = torch.cross(rightup - rightdown, leftdown - rightdown, dim=-1)
        leftxdown = torch.cross(leftup - rightup, rightdown - rightup, dim=-1)
        downxright = torch.cross(leftdown - leftup, rightup - leftup, dim=-1)
        rightxup = torch.cross(rightdown - leftdown, leftup - leftdown, dim=-1)

        gt_leftup, gt_rightup, gt_leftdown, gt_rightdown = (
            gt_points[..., :-1, :-1, :],
            gt_points[..., :-1, 1:, :],
            gt_points[..., 1:, :-1, :],
            gt_points[..., 1:, 1:, :],
        )
        gt_upxleft = torch.cross(
            gt_rightup - gt_rightdown, gt_leftdown - gt_rightdown, dim=-1
        )
        gt_leftxdown = torch.cross(
            gt_leftup - gt_rightup, gt_rightdown - gt_rightup, dim=-1
        )
        gt_downxright = torch.cross(
            gt_leftdown - gt_leftup, gt_rightup - gt_leftup, dim=-1
        )
        gt_rightxup = torch.cross(
            gt_rightdown - gt_leftdown, gt_leftup - gt_leftdown, dim=-1
        )

        mask_leftup, mask_rightup, mask_leftdown, mask_rightdown = (
            mask[..., :-1, :-1],
            mask[..., :-1, 1:],
            mask[..., 1:, :-1],
            mask[..., 1:, 1:],
        )
        mask_upxleft = mask_rightup & mask_leftdown & mask_rightdown
        mask_leftxdown = mask_leftup & mask_rightdown & mask_rightup
        mask_downxright = mask_leftdown & mask_rightup & mask_leftup
        mask_rightxup = mask_rightdown & mask_leftup & mask_leftdown

        MIN_ANGLE, MAX_ANGLE, BETA_RAD = (
            math.radians(1),
            math.radians(90),
            math.radians(3),
        )

        loss = (
            mask_upxleft
            * _smooth(
                angle_diff_vec3(upxleft, gt_upxleft).clamp(MIN_ANGLE, MAX_ANGLE),
                beta=BETA_RAD,
            )
            + mask_leftxdown
            * _smooth(
                angle_diff_vec3(leftxdown, gt_leftxdown).clamp(MIN_ANGLE, MAX_ANGLE),
                beta=BETA_RAD,
            )
            + mask_downxright
            * _smooth(
                angle_diff_vec3(downxright, gt_downxright).clamp(MIN_ANGLE, MAX_ANGLE),
                beta=BETA_RAD,
            )
            + mask_rightxup
            * _smooth(
                angle_diff_vec3(rightxup, gt_rightxup).clamp(MIN_ANGLE, MAX_ANGLE),
                beta=BETA_RAD,
            )
        )

        loss = loss.mean() / (4 * max(points.shape[-3:-1]))

        return loss

    def forward(self, pred, gt):
        pred_local_pts = pred["local_points"]
        gt_local_pts = gt["local_points"]
        valid_masks = gt["valid_masks"]
        details = dict()
        final_loss = 0.0

        B, N, H, W, _ = pred_local_pts.shape

        weights_ = gt_local_pts[..., 2]
        weights_ = weights_.clamp_min(
            0.1 * weighted_mean(weights_, valid_masks, dim=(-2, -1), keepdim=True)
        )
        weights_ = 1 / (weights_ + 1e-6)

        # alignment
        with torch.no_grad():
            xyz_pred_local = self.prepare_ROE(
                pred_local_pts.reshape(B, N, H, W, 3),
                valid_masks.reshape(B, N, H, W),
                target_size=self.local_align_res,
            ).contiguous()
            xyz_gt_local = self.prepare_ROE(
                gt_local_pts.reshape(B, N, H, W, 3),
                valid_masks.reshape(B, N, H, W),
                target_size=self.local_align_res,
            ).contiguous()
            xyz_weights_local = self.prepare_ROE(
                (weights_[..., None]).reshape(B, N, H, W, 1),
                valid_masks.reshape(B, N, H, W),
                target_size=self.local_align_res,
            ).contiguous()[:, :, 0]

            S_opt_local = align_points_scale(
                xyz_pred_local, xyz_gt_local, xyz_weights_local
            )
            S_opt_local[S_opt_local <= 0] *= -1

        aligned_local_pts = S_opt_local.view(B, 1, 1, 1, 1) * pred_local_pts

        # local point loss
        local_pts_loss = (
            self.criteria_local(
                aligned_local_pts[valid_masks].float(),
                gt_local_pts[valid_masks].float(),
            )
            * weights_[valid_masks].float()[..., None]
        )

        # conf loss
        if self.train_conf:
            pred_conf = pred["conf"]

            # probability loss
            valid = (
                local_pts_loss.detach().mean(-1, keepdims=True)
                < self.expected_dist_thresh
            )
            local_conf_loss = self.conf_loss_fn(pred_conf[valid_masks], valid.float())

            sky_mask = self.predict_sky_mask(
                gt["imgs"].reshape(B * N, 3, H, W)
            ).reshape(B, N, H, W)
            sky_mask[valid_masks] = False
            if sky_mask.sum() == 0:
                sky_mask_loss = 0.0 * aligned_local_pts.mean()
            else:
                sky_mask_loss = self.conf_loss_fn(
                    pred_conf[sky_mask], torch.zeros_like(pred_conf[sky_mask])
                )

            final_loss += 0.05 * (local_conf_loss + sky_mask_loss)
            details["local_conf_loss"] = local_conf_loss + sky_mask_loss

        final_loss += local_pts_loss.mean()
        details["local_pts_loss"] = local_pts_loss.mean()

        # normal loss
        normal_batch_id = [
            i
            for i in range(len(gt["dataset_names"]))
            if gt["dataset_names"][i]
            in __HIGH_QUALITY_DATASETS__ + __MIDDLE_QUALITY_DATASETS__
        ]
        if len(normal_batch_id) == 0:
            normal_loss = 0.0 * aligned_local_pts.mean()
        else:
            normal_loss = self.noraml_loss(
                aligned_local_pts[normal_batch_id],
                gt_local_pts[normal_batch_id],
                valid_masks[normal_batch_id],
            )
            final_loss += normal_loss.mean()
        details["normal_loss"] = normal_loss.mean()

        # [Optional] Global Point Loss
        if "global_points" in pred and pred["global_points"] is not None:
            gt_pts = gt["global_points"]

            pred_global_pts = pred["global_points"] * S_opt_local.view(B, 1, 1, 1, 1)
            global_pts_loss = (
                self.criteria_local(
                    pred_global_pts[valid_masks].float(), gt_pts[valid_masks].float()
                )
                * weights_[valid_masks].float()[..., None]
            )

            final_loss += global_pts_loss.mean()
            details["global_pts_loss"] = global_pts_loss.mean()

        return final_loss, details, S_opt_local


# ---------------------------------------------------------------------------
# CameraLoss: Affine-invariant Camera Pose
# ---------------------------------------------------------------------------


class CameraLoss(nn.Module):
    def __init__(self, alpha=100):
        super().__init__()
        self.alpha = alpha

    def rot_ang_loss(self, R, Rgt, eps=1e-6):
        """
        Args:
            R: estimated rotation matrix [B, 3, 3]
            Rgt: ground-truth rotation matrix [B, 3, 3]
        Returns:
            R_err: rotation angular error
        """
        residual = torch.matmul(R.transpose(1, 2), Rgt)
        trace = torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1)
        cosine = (trace - 1) / 2
        R_err = torch.acos(
            torch.clamp(cosine, -1.0 + eps, 1.0 - eps)
        )  # handle numerical errors and NaNs
        return R_err.mean()  # [0, 3.14]

    def forward(self, pred, gt, scale):
        pred_pose = pred["camera_poses"]
        gt_pose = gt["camera_poses"]

        B, N, _, _ = pred_pose.shape

        pred_pose_align = pred_pose.clone()
        pred_pose_align[..., :3, 3] *= scale.view(B, 1, 1)

        pred_w2c = se3_inverse(pred_pose_align)
        gt_w2c = se3_inverse(gt_pose)

        pred_w2c_exp = pred_w2c.unsqueeze(2)
        pred_pose_exp = pred_pose_align.unsqueeze(1)

        gt_w2c_exp = gt_w2c.unsqueeze(2)
        gt_pose_exp = gt_pose.unsqueeze(1)

        pred_rel_all = torch.matmul(pred_w2c_exp, pred_pose_exp)
        gt_rel_all = torch.matmul(gt_w2c_exp, gt_pose_exp)

        mask = ~torch.eye(N, dtype=torch.bool, device=pred_pose.device)

        t_pred = pred_rel_all[..., :3, 3][:, mask, ...]
        R_pred = pred_rel_all[..., :3, :3][:, mask, ...]

        t_gt = gt_rel_all[..., :3, 3][:, mask, ...]
        R_gt = gt_rel_all[..., :3, :3][:, mask, ...]

        trans_loss = F.huber_loss(t_pred, t_gt, reduction="mean", delta=0.1)

        rot_loss = self.rot_ang_loss(R_pred.reshape(-1, 3, 3), R_gt.reshape(-1, 3, 3))

        total_loss = self.alpha * trans_loss + rot_loss

        return total_loss, dict(trans_loss=trans_loss, rot_loss=rot_loss)


# ---------------------------------------------------------------------------
# Final Loss
# ---------------------------------------------------------------------------


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Compute the DICE loss with various strategies.
    Args:
        inputs: A float tensor of shape (B, V, H, W).
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs_sig = inputs.sigmoid()

    # Per-view loss calculation
    inputs_flat = inputs_sig.flatten(2)  # (B, V, H*W)
    targets_flat = targets.flatten(2)  # (B, V, H*W)
    numerator = 2 * (inputs_flat * targets_flat).sum(-1)  # (B, V)
    denominator = inputs_flat.sum(-1) + targets_flat.sum(-1)  # (B, V)
    per_view_loss = 1 - (numerator + eps) / (denominator + eps)  # (B, V)

    weights = torch.ones_like(per_view_loss)
    no_target_mask = targets_flat.sum(-1) == 0
    if no_target_mask.any():
        num_no_target_per_item = no_target_mask.sum(dim=1, keepdim=True)
        weights_for_no_target = 1.0 / torch.clamp(num_no_target_per_item, min=1)
        weights = torch.where(no_target_mask, weights_for_no_target, weights)
    per_view_loss = per_view_loss * weights

    final_loss = per_view_loss.mean()

    return final_loss


def iou_score(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Compute the IoU score
    Args:
        inputs: A float tensor of shape (B, V, H, W).
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    # binary
    inputs = (inputs > 0.5).float()  # (B, V, H, W)
    # flatten H, W
    inputs = inputs.flatten(2)  # (B, V, H*W)
    targets = targets.flatten(2)  # (B, V, H*W)
    numerator = (inputs * targets).sum(-1)  # (B, V)
    denominator = inputs.sum(-1) + targets.sum(-1) - numerator  # (B, V)
    score = (numerator + eps) / (denominator + eps)  # (B, V)
    score = score * (targets.sum(-1) > 0).float()  # (B, V)
    score = torch.where(
        (targets.sum(-1) > 0).float().sum(-1) > 0,
        score.sum(-1) / (targets.sum(-1) > 0).float().sum(-1),
        torch.zeros_like(score[:, 0]),
    )  # (B)
    return score.mean()


def iou_score_global(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Compute the IoU score
    Args:
        inputs: A float tensor of arbitrary shape..
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()  # (B, V, H, W)
    # binary
    inputs = (inputs > 0.5).float()  # (B, V, H, W)
    # flatten
    inputs = inputs.flatten(1)  # (B, V*H*W)
    targets = targets.flatten(1)  # (B, V*H*W)
    numerator = (inputs * targets).sum(-1)  # (B)
    denominator = inputs.sum(-1) + targets.sum(-1) - numerator  # (B)
    score = (numerator + eps) / (denominator + eps)  # (B)
    return score.mean()


def iou_score_global_per_sample(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Computes global IoU for each sample in the batch.
    Returns a tensor of shape (B,).
    """
    inputs = inputs.sigmoid()
    inputs = (inputs > 0.5).float()
    inputs = inputs.flatten(1)
    targets = targets.flatten(1)
    numerator = (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1) - numerator
    score = (numerator + eps) / (denominator + eps)
    return score


def iou_score_per_view(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Computes IoU for each view for each sample in the batch.
    Returns a tensor of shape (B, V).
    """
    inputs = inputs.sigmoid()
    inputs = (inputs > 0.5).float()  # (B, V, H, W)
    # flatten H, W
    inputs_flat = inputs.flatten(2)  # (B, V, H*W)
    targets_flat = targets.flatten(2)  # (B, V, H*W)
    numerator = (inputs_flat * targets_flat).sum(-1)  # (B, V)
    denominator = inputs_flat.sum(-1) + targets_flat.sum(-1) - numerator  # (B, V)
    score_per_view = (numerator + eps) / (denominator + eps)  # (B, V)
    return score_per_view


class ReferringMaskLoss(nn.Module):
    def __init__(
        self,
        weight_dict=None,
        layer_weight=0.5,
    ):
        super().__init__()
        self.weight_dict = (
            weight_dict if weight_dict is not None else {"loss_mask": 1, "loss_dice": 1}
        )
        self.layer_weight = layer_weight

    def forward(self, pred, gt, current_epoch=None, total_epochs=None):
        pred_masks = pred["referring_mask_pred"]
        gt_masks = gt["referring_masks"]  # (B, V, H, W)

        num_masks = gt_masks.shape[0] * gt_masks.shape[1]

        losses = {}
        losses["loss_mask"] = F.binary_cross_entropy_with_logits(
            pred_masks, gt_masks.float()
        )
        losses["loss_dice"] = dice_loss(pred_masks, gt_masks)
        losses["iou_score"] = iou_score_global(pred_masks, gt_masks)
        iou_global_per_sample = iou_score_global_per_sample(pred_masks, gt_masks)
        iou_per_view = iou_score_per_view(pred_masks, gt_masks)
        # iou score just in frame with target
        losses["iou_score_in_frame_with_target"] = iou_score(pred_masks, gt_masks)
        total_loss = (
            self.weight_dict["loss_mask"] * losses["loss_mask"]
            + self.weight_dict["loss_dice"] * losses["loss_dice"]
        )
        # Record the proportion of samples without a target, i.e., the proportion of samples where all views have no target.
        view_has_target = (gt_masks.sum(dim=(-1, -2)) > 0).float()  # (B, V)
        sample_no_target = (view_has_target.sum(-1) == 0).float()  # (B)
        losses["rate_no_target"] = sample_no_target.mean()

        # Record the average ratio of frames with a target to the total number of frames in each sample.
        view_has_target = gt_masks.sum(dim=(-1, -2)) > 0  # (B, V)
        rate_view_has_target = view_has_target.float().mean(-1)  # (B)
        losses["rate_frame_with_target"] = rate_view_has_target.mean()

        # Record the pixel proportion of the target in each sample.
        pixel_rate_per_view = gt_masks.float().mean(dim=(-1, -2))  # (B, V)
        losses["rate_pixel_with_target"] = pixel_rate_per_view.mean()

        # Record the average pixel proportion of the target in frames that contain the target.
        if view_has_target.any():
            rate_pixel_in_target_frame = pixel_rate_per_view[view_has_target].mean()
        else:
            rate_pixel_in_target_frame = torch.tensor(0.0, device=gt_masks.device)
        losses["rate_pixel_in_target_frame"] = rate_pixel_in_target_frame
        # If there are prediction results for intermediate layers, calculate their losses.
        if "layer_referring_mask_preds" in pred:
            layer_preds = pred["layer_referring_mask_preds"]
            layer_losses = {}
            for i, layer_pred in enumerate(layer_preds):
                layer_losses[f"loss_mask_layer_{i}"] = (
                    F.binary_cross_entropy_with_logits(layer_pred, gt_masks.float())
                )
                layer_losses[f"loss_dice_layer_{i}"] = dice_loss(layer_pred, gt_masks)
                layer_losses[f"iou_score_layer_{i}"] = iou_score_global(
                    layer_pred, gt_masks
                )

                # Add intermediate layer losses to the total loss, multiplied by a weight coefficient.
                total_loss += self.layer_weight * (
                    self.weight_dict["loss_mask"] * layer_losses[f"loss_mask_layer_{i}"]
                    + self.weight_dict["loss_dice"]
                    * layer_losses[f"loss_dice_layer_{i}"]
                )

            # Add intermediate layer losses to details.
            losses.update(layer_losses)

        # Save detached versions of all losses for logging
        details = {f"refer_{k}": v.detach() for k, v in losses.items()}
        details["refer_iou_score_global_per_sample"] = iou_global_per_sample.detach()
        details["refer_iou_per_view"] = iou_per_view.detach()
        return total_loss, details


class VoxelObjectContrastiveLoss(nn.Module):
    """3D voxel-deduplicated object-text InfoNCE loss within each scene."""

    def __init__(self, voxel_size=0.1, temperature=0.07, patch_size=14):
        super().__init__()
        self.voxel_size = voxel_size
        self.temperature = temperature
        self.patch_size = patch_size

    @torch.no_grad()
    def downsample_geometry(self, pts3d, valid_masks, instance_maps, patch_h, patch_w):
        B, N, H, W = instance_maps.shape
        ps = self.patch_size
        assert H == patch_h * ps and W == patch_w * ps, (
            f"Expected ({patch_h * ps}, {patch_w * ps}), got ({H}, {W})"
        )

        inst_blocks = (
            instance_maps.reshape(B, N, patch_h, ps, patch_w, ps)
            .permute(0, 1, 2, 4, 3, 5)
            .reshape(B, N, patch_h, patch_w, ps * ps)
        )
        valid_blocks = (
            valid_masks.reshape(B, N, patch_h, ps, patch_w, ps)
            .permute(0, 1, 2, 4, 3, 5)
            .reshape(B, N, patch_h, patch_w, ps * ps)
        )
        pts_blocks = (
            pts3d.float()
            .reshape(B, N, patch_h, ps, patch_w, ps, 3)
            .permute(0, 1, 2, 4, 3, 5, 6)
            .reshape(B, N, patch_h, patch_w, ps * ps, 3)
        )

        center = (ps // 2) * ps + (ps // 2)
        inst_patch = inst_blocks[..., center]
        same_inst_valid = (inst_blocks == inst_patch.unsqueeze(-1)) & valid_blocks
        counts = same_inst_valid.sum(dim=-1)
        pts_patch = (pts_blocks * same_inst_valid.unsqueeze(-1)).sum(
            dim=-2
        ) / counts.clamp_min(1).unsqueeze(-1)
        valid_patch = (counts > 0) & (inst_patch > 0)
        return pts_patch, valid_patch, inst_patch

    def forward(
        self,
        vis_feat,
        text_feat,
        pts_patch,
        valid_patch,
        inst_patch,
        target_inst_ids,
        sample_mask=None,
    ):
        vis_feat = vis_feat.float()
        text_feat = text_feat.float()
        B = vis_feat.shape[0]
        D = vis_feat.shape[-1]
        device = vis_feat.device

        losses = []
        accs = []
        num_objs_list = []

        for b in range(B):
            if sample_mask is not None and not bool(sample_mask[b].item()):
                continue
            t_id = int(target_inst_ids[b].item())
            if t_id <= 0:
                continue

            mask_b = valid_patch[b]
            if not mask_b.any():
                continue

            f_valid = vis_feat[b][mask_b]  # (K, D)
            p_valid = pts_patch[b][mask_b]  # (K, 3)
            i_valid = inst_patch[b][mask_b]  # (K,)

            # 1. Deduplicate multi-view observations falling into the same 3D voxel
            v_coord = torch.floor(p_valid / self.voxel_size).long()
            keys = torch.cat([i_valid.unsqueeze(-1), v_coord], dim=-1)  # (K, 4)
            uniq_keys, inv_idx = torch.unique(keys, dim=0, return_inverse=True)
            num_voxels = uniq_keys.shape[0]

            voxel_feats = torch.zeros(num_voxels, D, device=device, dtype=f_valid.dtype)
            voxel_feats.index_add_(0, inv_idx, f_valid)
            voxel_counts = (
                torch.bincount(inv_idx, minlength=num_voxels)
                .clamp_min(1)
                .to(f_valid.dtype)
            )
            voxel_feats = voxel_feats / voxel_counts.unsqueeze(-1)

            # 2. Aggregate unique 3D voxel features per object instance
            uniq_insts, inst_inv = torch.unique(uniq_keys[:, 0], return_inverse=True)
            num_objs = uniq_insts.shape[0]
            if num_objs < 2:
                continue

            pos_matches = (uniq_insts == t_id).nonzero(as_tuple=False)
            if pos_matches.numel() == 0:
                continue
            pos_idx = pos_matches[0, 0]

            obj_feats = torch.zeros(num_objs, D, device=device, dtype=f_valid.dtype)
            obj_feats.index_add_(0, inst_inv, voxel_feats)
            obj_counts = (
                torch.bincount(inst_inv, minlength=num_objs)
                .clamp_min(1)
                .to(f_valid.dtype)
            )
            obj_feats = obj_feats / obj_counts.unsqueeze(-1)

            # 3. Object-axis InfoNCE within the same text-conditioned feature field
            obj_feats = F.normalize(obj_feats, dim=-1)
            t_vec = F.normalize(text_feat[b], dim=-1)
            logits = torch.matmul(obj_feats, t_vec) / self.temperature
            losses.append(F.cross_entropy(logits.unsqueeze(0), pos_idx.unsqueeze(0)))
            accs.append((logits.argmax() == pos_idx).float())
            num_objs_list.append(float(num_objs))

        if not losses:
            zero = 0.0 * (vis_feat.sum() + text_feat.sum())
            return zero, {
                "acc": torch.tensor(0.0, device=device),
                "num_objs": torch.tensor(0.0, device=device),
            }

        loss = torch.stack(losses).mean()
        stats = {
            "acc": torch.stack(accs).mean().detach(),
            "num_objs": torch.tensor(
                sum(num_objs_list) / len(num_objs_list), device=device
            ),
        }
        return loss, stats


class MVGGTLoss(nn.Module):
    def __init__(
        self,
        train_conf=False,
        use_referring_segmentation=False,
        referring_loss_weight_dict=None,
        referring_layer_weight=0.5,
        neg_seg_weight=1.0,
        contrastive_loss_weight=0.0,
        contrastive_voxel_size=0.1,
        contrastive_temp=0.07,
    ):
        super().__init__()
        self.point_loss = PointLoss(train_conf=train_conf)
        self.camera_loss = CameraLoss()
        self.use_referring_segmentation = use_referring_segmentation
        self.neg_seg_weight = neg_seg_weight
        self.contrastive_loss_weight = contrastive_loss_weight
        if self.use_referring_segmentation:
            self.referring_mask_loss = ReferringMaskLoss(
                weight_dict=referring_loss_weight_dict,
                layer_weight=referring_layer_weight,
            )
            if self.contrastive_loss_weight > 0:
                self.voxel_contrastive_loss = VoxelObjectContrastiveLoss(
                    voxel_size=contrastive_voxel_size,
                    temperature=contrastive_temp,
                )

    def prepare_gt(self, gt):
        gt_pts = torch.stack([view["pts3d"] for view in gt], dim=1)
        masks = torch.stack([view["valid_mask"] for view in gt], dim=1)
        poses = torch.stack([view["camera_pose"] for view in gt], dim=1)
        if self.use_referring_segmentation and gt[0]["referring_mask"] is not None:
            referring_masks = torch.stack(
                [view["referring_mask"] for view in gt], dim=1
            )

        B, N, H, W, _ = gt_pts.shape

        # transform to first frame camera coordinate
        w2c_target = se3_inverse(poses[:, 0])
        gt_pts = torch.einsum(
            "bij, bnhwj -> bnhwi", w2c_target, homogenize_points(gt_pts)
        )[..., :3]
        poses = torch.einsum("bij, bnjk -> bnik", w2c_target, poses)

        # normalize points
        valid_batch = masks.sum([-1, -2, -3]) > 0
        if valid_batch.sum() > 0:
            B_ = valid_batch.sum()
            all_pts = gt_pts[valid_batch].clone()
            all_pts[~masks[valid_batch]] = 0
            all_pts = all_pts.reshape(B_, N, -1, 3)
            all_dis = all_pts.norm(dim=-1)
            norm_factor = all_dis.sum(dim=[-1, -2]) / (
                masks[valid_batch].float().sum(dim=[-1, -2, -3]) + 1e-8
            )

            gt_pts[valid_batch] = (
                gt_pts[valid_batch] / norm_factor[..., None, None, None, None]
            )
            poses[valid_batch, ..., :3, 3] /= norm_factor[..., None, None]

        extrinsics = se3_inverse(poses)
        gt_local_pts = torch.einsum(
            "bnij, bnhwj -> bnhwi", extrinsics, homogenize_points(gt_pts)
        )[..., :3]

        dataset_names = gt[0]["dataset"]

        return dict(
            imgs=torch.stack([view["img"] for view in gt], dim=1),
            global_points=gt_pts,
            local_points=gt_local_pts,
            valid_masks=masks,
            camera_poses=poses,
            referring_masks=referring_masks
            if self.use_referring_segmentation
            else None,
            dataset_names=dataset_names,
        )

    def normalize_pred(self, pred, gt):
        local_points = pred["local_points"]
        camera_poses = pred["camera_poses"]
        B, N, H, W, _ = local_points.shape
        masks = gt["valid_masks"]

        # normalize predict points
        all_pts = local_points.clone()
        all_pts[~masks] = 0
        all_pts = all_pts.reshape(B, N, -1, 3)
        all_dis = all_pts.norm(dim=-1)
        norm_factor = all_dis.sum(dim=[-1, -2]) / (
            masks.float().sum(dim=[-1, -2, -3]) + 1e-8
        )
        local_points = local_points / norm_factor[..., None, None, None, None]

        if "global_points" in pred and pred["global_points"] is not None:
            pred["global_points"] /= norm_factor[..., None, None, None, None]

        camera_poses_normalized = camera_poses.clone()
        camera_poses_normalized[..., :3, 3] /= norm_factor.view(B, 1, 1)

        pred["local_points"] = local_points
        pred["camera_poses"] = camera_poses_normalized

        return pred

    def forward(
        self,
        pred,
        gt_raw,
        current_epoch=None,
        total_epochs=None,
        batched_text=None,
    ):
        gt = self.prepare_gt(gt_raw)
        pred = self.normalize_pred(pred, gt)

        final_loss = 0.0
        details = dict()

        # Local Point Loss
        point_loss, point_loss_details, scale = self.point_loss(pred, gt)
        final_loss += point_loss if not self.use_referring_segmentation else 0.0
        details.update(point_loss_details)

        # Camera Loss
        camera_loss, camera_loss_details = self.camera_loss(pred, gt, scale)
        final_loss += camera_loss * 0.1 if not self.use_referring_segmentation else 0.0
        details.update(camera_loss_details)

        if (
            self.use_referring_segmentation
            and "referring_mask_pred" in pred
            and "referring_masks" in gt
        ):
            referring_loss, referring_loss_details = self.referring_mask_loss(
                pred, gt, current_epoch=current_epoch, total_epochs=total_epochs
            )
            final_loss += referring_loss
            details.update(referring_loss_details)

            # Paired distractor swapped-text segmentation loss
            if (
                self.neg_seg_weight > 0
                and "neg_referring_mask_pred" in pred
                and gt_raw[0].get("neg_referring_mask") is not None
            ):
                neg_gt_masks = torch.stack(
                    [view["neg_referring_mask"] for view in gt_raw], dim=1
                )
                has_pair = (
                    batched_text.get("has_neg_pair")
                    if batched_text is not None
                    else None
                )
                if has_pair is None or has_pair.all():
                    neg_pred = {"referring_mask_pred": pred["neg_referring_mask_pred"]}
                    if "neg_layer_referring_mask_preds" in pred:
                        neg_pred["layer_referring_mask_preds"] = pred[
                            "neg_layer_referring_mask_preds"
                        ]
                    neg_gt = {"referring_masks": neg_gt_masks}
                    valid_neg = True
                elif has_pair.any():
                    neg_pred = {
                        "referring_mask_pred": pred["neg_referring_mask_pred"][has_pair]
                    }
                    if "neg_layer_referring_mask_preds" in pred:
                        neg_pred["layer_referring_mask_preds"] = [
                            p[has_pair] for p in pred["neg_layer_referring_mask_preds"]
                        ]
                    neg_gt = {"referring_masks": neg_gt_masks[has_pair]}
                    valid_neg = True
                else:
                    valid_neg = False

                if valid_neg:
                    neg_loss, neg_details = self.referring_mask_loss(
                        neg_pred,
                        neg_gt,
                        current_epoch=current_epoch,
                        total_epochs=total_epochs,
                    )
                    final_loss += self.neg_seg_weight * neg_loss
                    details["neg_refer_loss_mask"] = neg_details["refer_loss_mask"]
                    details["neg_refer_loss_dice"] = neg_details["refer_loss_dice"]
                    details["neg_refer_iou_score"] = neg_details["refer_iou_score"]

            # 3D voxel-deduplicated object-text contrastive loss
            if (
                self.contrastive_loss_weight > 0
                and "contrastive_vis_feat" in pred
                and batched_text is not None
                and gt_raw[0].get("instance_map") is not None
            ):
                pts3d_world = torch.stack([view["pts3d"] for view in gt_raw], dim=1)
                instance_maps = torch.stack(
                    [view["instance_map"] for view in gt_raw], dim=1
                )
                patch_h, patch_w = pred["contrastive_vis_feat"].shape[2:4]
                pts_patch, valid_patch, inst_patch = (
                    self.voxel_contrastive_loss.downsample_geometry(
                        pts3d_world,
                        gt["valid_masks"],
                        instance_maps,
                        patch_h,
                        patch_w,
                    )
                )

                pos_target_inst_ids = batched_text["target_id"] + 1
                pos_c_loss, pos_c_stats = self.voxel_contrastive_loss(
                    pred["contrastive_vis_feat"],
                    pred["contrastive_text_feat"],
                    pts_patch,
                    valid_patch,
                    inst_patch,
                    pos_target_inst_ids,
                )

                if (
                    "neg_contrastive_vis_feat" in pred
                    and "neg_target_id" in batched_text
                ):
                    neg_target_inst_ids = batched_text["neg_target_id"] + 1
                    neg_c_loss, neg_c_stats = self.voxel_contrastive_loss(
                        pred["neg_contrastive_vis_feat"],
                        pred["neg_contrastive_text_feat"],
                        pts_patch,
                        valid_patch,
                        inst_patch,
                        neg_target_inst_ids,
                        sample_mask=batched_text.get("has_neg_pair"),
                    )
                    c_loss = 0.5 * (pos_c_loss + neg_c_loss)
                    c_acc = 0.5 * (pos_c_stats["acc"] + neg_c_stats["acc"])
                else:
                    c_loss = pos_c_loss
                    c_acc = pos_c_stats["acc"]

                final_loss += self.contrastive_loss_weight * c_loss
                details["voxel_contrastive_loss"] = c_loss.detach()
                details["voxel_contrastive_acc"] = c_acc
                details["voxel_contrastive_num_objs"] = pos_c_stats["num_objs"]

        return final_loss, details

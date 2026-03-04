import os
import torch
from torch import nn
from functools import partial
import nibabel as nib
from src.utils import safe_get_source

import rff
import logging

logging.basicConfig(level=logging.INFO)


def safe_get_source(sources: list):
    assert len(set(sources)) == 1
    return sources[0]


class MaskRegistered(nn.Module):
    def __init__(self):
        super().__init__()
        for subj in range(1, 9):
            path = os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                f"data/roi/subj0{subj}/nsdgeneral.nii.gz",
            )
            visual_mask = torch.as_tensor(nib.load(path).get_fdata()).long() > 0
            self.register_buffer(f"visual_mask_subject_{subj}", visual_mask)

    def get_mask(self, subject):
        if isinstance(subject, list):
            subject = safe_get_source(subject)
        mask = getattr(self, f"visual_mask_{subject}")
        return mask

    def get_masks(self, subjects):
        return [getattr(self, f"visual_mask_{subject}") for subject in subjects]


class NeuroscienceInformedAttentionLayer(nn.Module):
    def __init__(
        self,
        size,
        rank=512,
    ):
        super().__init__()
        self.size = size
        self.rank = rank

        self.query_embeddings = nn.Parameter(torch.randn(1, size, rank))
        nn.init.xavier_uniform_(self.query_embeddings)

    def forward(self, values, keys=None, context=None):
        """
        query - (2, B, S, H)
        values - (B, L)
        keys - (B, L, H)
        """
        query = self.query_embeddings.unsqueeze(1).expand(
            -1, values.size(0), -1, -1
        )  # (2, B, S, H)
        unnormalized_weights = query @ keys.transpose(1, 2).unsqueeze(0)  # (2, B, S, L)

        weight = unnormalized_weights[0]  # (B, S, L)
        weight = weight.softmax(-1)
        out = (values.unsqueeze(-2) @ weight.transpose(1, 2)).squeeze(1)
        return out


class NeuroscienceInformedAttention(MaskRegistered):
    def __init__(
        self,
        n_fmri_tokens=128,
        token_dim=1024,
        rank=128,
        pe_method="gauss",
        hidden_dim=1024,
        act_first=False,
        n_mlp_layers=4,
        norm_type="ln",
        **kwargs,
    ):
        super().__init__()
        # --- ROI Virtual Lesion (auto-patch) ---
        lesion_mode = kwargs.pop('lesion_mode', 'none')
        lesion_roi = kwargs.pop('lesion_roi', None)
        lesion_seed = kwargs.pop('lesion_seed', 42)
        lesion_value = kwargs.pop('lesion_value', 0.0)

        self.lesion_mode = str(lesion_mode)
        self.lesion_roi = lesion_roi
        self.lesion_seed = int(lesion_seed)
        self.lesion_value = float(lesion_value)
        self._lesion_logged = set()
        self._lesion_cache = {}

        valid_modes = {'none', 'roi_zero', 'random_size_matched'}
        if self.lesion_mode not in valid_modes:
            raise ValueError(f"Invalid lesion_mode={self.lesion_mode}. Choose from {sorted(valid_modes)}")
        if self.lesion_mode != 'none' and self.lesion_roi is None:
            raise ValueError("lesion_roi must be set when lesion_mode != 'none'")

        if kwargs:
            raise TypeError(f"Unexpected extra args in NeuroscienceInformedAttention: {sorted(kwargs.keys())}")
        # --- end ROI Virtual Lesion ---
        self.n_fmri_tokens = n_fmri_tokens
        self.pe_method = pe_method
        out_dim = n_fmri_tokens * token_dim
        norm_func = (
            partial(nn.BatchNorm1d, num_features=hidden_dim)
            if norm_type == "bn"
            else partial(nn.LayerNorm, normalized_shape=hidden_dim)
        )
        act_fn = partial(nn.ReLU, inplace=True) if norm_type == "bn" else nn.GELU
        act_and_norm = (act_fn, norm_func) if act_first else (norm_func, act_fn)

        self.neuro_informed_attn = NeuroscienceInformedAttentionLayer(
            size=hidden_dim, rank=rank
        )
        assert pe_method in ["embed", "sin", "coord", "gauss", "none"]
        if self.pe_method == "sin":
            self.coords_encoding = PositionalEncoding(128, max_len=100)
            self.coords_transform = nn.Sequential(
                nn.Linear(128 * 3, 128 * 3),
                nn.GELU(),
                nn.Linear(128 * 3, 128 * 3),
                nn.GELU(),
                nn.Linear(128 * 3, rank),
            )
        elif self.pe_method == "coord":
            self.coords_transform = nn.Sequential(
                nn.Linear(3, rank),
                nn.GELU(),
                nn.Linear(rank, rank),
                nn.GELU(),
                nn.Linear(rank, rank),
            )
        elif self.pe_method == "gauss":
            self.coords_encoding = rff.layers.GaussianEncoding(
                sigma=5.0, input_size=3, encoded_size=192
            )
            self.coords_transform = nn.Sequential(
                nn.Linear(192 * 2, rank),
                nn.GELU(),
                nn.Linear(rank, rank),
                nn.GELU(),
                nn.Linear(rank, rank),
            )
        else:
            raise ValueError("Unsupported pe method.")

        self.neuro_informed_attn_post = nn.Sequential(
            *[item() for item in act_and_norm],
            nn.Dropout(0.5),
        )
        self.n_mlp_layers = n_mlp_layers
        self.mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    *[item() for item in act_and_norm],
                    nn.Dropout(0.15),
                )
                for _ in range(n_mlp_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, out_dim)

        rois = {
            name: {
                f"subject_{subj}": torch.as_tensor(
                    nib.load(f"data/roi/subj0{subj}/{name}.nii.gz")
                    .get_fdata()
                    .astype("int")
                )
                for subj in range(1, 9)
            }
            for name in [
                "HCP_MMP1",
                "Kastner2015",
                # 'corticalsulc',
                # 'streams',
                "prf-visualrois",
                # 'prf-eccrois',
                "floc-faces",
                # 'floc-words',
                "floc-places",
                # 'floc-bodies',
                # 'thalamus',
                # 'MTL',
            ]
        }
        n_regions = {name: 0 for name in rois.keys()}
        for name in rois.keys():
            for subject_i, roi_of_subject in rois[name].items():
                self.register_buffer(f"roi_{name}_{subject_i}", roi_of_subject)
                n_regions[name] = max(n_regions[name], roi_of_subject.max() + 1)
        roi_embed_dim = 32
        self.roi_embeds = nn.ParameterDict(
            {
                name: nn.Parameter(torch.randn(n_regions[name], roi_embed_dim))
                for name, roi in rois.items()
            }
        )
        for key, value in self.roi_embeds.items():
            nn.init.xavier_uniform_(value)
        if self.pe_method == "none":
            self.region_feature_project = nn.Linear(roi_embed_dim * len(rois), rank)
        else:
            self.region_feature_project = nn.Linear(
                roi_embed_dim * len(rois) + rank, rank
            )
        self.region_feature_project = nn.Linear(roi_embed_dim * len(rois) + rank, rank)

    def _resolve_subject_id(self, subject) -> int:
        # subject may be int, 'subject_1', ['subject_1'], etc.
        if isinstance(subject, list) and subject:
            subject = subject[0]
        s = str(subject)
        digits = ''.join(ch for ch in s if ch.isdigit())
        if not digits:
            raise ValueError(f"Could not parse subject id from: {subject}")
        return int(digits)

    def _get_roi_tensor(self, subject) -> 'torch.Tensor':
        roi_key = str(self.lesion_roi).replace('-', '_')
        sid = self._resolve_subject_id(subject)
        # Search registered buffers for something like roi_<roi_key>...<sid>
        cand = [k for k in self._buffers.keys() if k.startswith('roi_') and roi_key in k and str(sid) in k]
        if not cand:
            raise RuntimeError(f"ROI buffer not found for roi={self.lesion_roi} (key={roi_key}) subject={sid}. Available roi buffers: {[k for k in self._buffers.keys() if k.startswith('roi_')][:20]}")
        return self._buffers[cand[0]]

    def _build_lesion_mask_1d(self, voxels_2d: 'torch.Tensor', subject, visual_mask_3d: 'torch.Tensor') -> 'torch.Tensor':
        L = int(voxels_2d.size(1))
        dev = str(voxels_2d.device)
        cache_key = (self.lesion_mode, str(self.lesion_roi), str(subject), self.lesion_seed, L, dev)
        if cache_key in self._lesion_cache:
            return self._lesion_cache[cache_key]

        roi = self._get_roi_tensor(subject)
        roi_mask = (roi[visual_mask_3d] > 0).to(device=voxels_2d.device)  # (L,)
        n_roi = int(roi_mask.sum().item())
        if n_roi <= 0:
            raise RuntimeError(f"ROI {self.lesion_roi} has 0 voxels after visual mask for subject={subject}")

        if self.lesion_mode == 'roi_zero':
            lesion_mask = roi_mask
        elif self.lesion_mode == 'random_size_matched':
            # deterministic randperm (CPU generator) -> move to device
            g = __import__('torch').Generator()
            g.manual_seed(self.lesion_seed)
            perm_cpu = __import__('torch').randperm(L, generator=g)[:n_roi]
            perm = perm_cpu.to(device=voxels_2d.device)
            lesion_mask = __import__('torch').zeros(L, dtype=__import__('torch').bool, device=voxels_2d.device)
            lesion_mask[perm] = True
        else:
            raise ValueError(f"Invalid lesion_mode={self.lesion_mode}")

        self._lesion_cache[cache_key] = lesion_mask
        return lesion_mask

    def _apply_lesion(self, voxels_2d: 'torch.Tensor', subject, visual_mask_3d: 'torch.Tensor') -> 'torch.Tensor':
        if self.lesion_mode == 'none':
            return voxels_2d
        lesion_mask = self._build_lesion_mask_1d(voxels_2d, subject, visual_mask_3d)
        B, L = voxels_2d.shape
        n_les = int(lesion_mask.sum().item())
        frac = n_les / float(L)
        log_key = (self.lesion_mode, str(self.lesion_roi), str(subject), self.lesion_seed, L)
        if log_key not in self._lesion_logged:
            __import__('logging').info(
                f"[ROI-LESION] mode={self.lesion_mode} roi={self.lesion_roi} subject={subject} seed={self.lesion_seed} "
                f"lesioned={n_les}/{L} ({frac:.3%}) value={self.lesion_value}"
            )
            self._lesion_logged.add(log_key)
        return voxels_2d.masked_fill(lesion_mask.unsqueeze(0).expand(B, -1), float(self.lesion_value))

    def forward(self, voxels, **kwargs):
        if not hasattr(self, '_roi_lesion_debug_logged'):
            import logging
            logging.info(f"[ROI-LESION-DEBUG] lesion_mode={getattr(self,'lesion_mode',None)} lesion_roi={getattr(self,'lesion_roi',None)} lesion_seed={getattr(self,'lesion_seed',None)}")
            logging.info(f"[ROI-LESION-DEBUG] kwargs keys={list(kwargs.keys())}")
            self._roi_lesion_debug_logged = True
        B = voxels.size(0)

        subj_arg = kwargs.get("subject", kwargs.get("subjects", None))
        if subj_arg is None:
            raise ValueError("forward() requires 'subject' (or 'subjects') in kwargs")

        subject = safe_get_source(subj_arg)
        mask = self.get_mask(subj_arg)

        if voxels.dim() > 2:
            voxels = voxels.masked_select(mask.unsqueeze(0)).view(B, -1)
            voxels = self._apply_lesion(voxels, subject=subject, visual_mask_3d=mask)
        if self.pe_method == "sin":
            coords1, coords2, coords3 = map(
                lambda x: self.coords_encoding(
                    x.unsqueeze(0).expand(B, -1).contiguous()
                ),
                torch.where(mask),
            )
            coords = self.coords_transform(
                torch.cat([coords1, coords2, coords3], dim=-1)
            )
        elif self.pe_method == "coord":
            coords = torch.stack(torch.where(mask))
            coords = coords.float() + 0.5
            coords = (
                coords.transpose(0, 1)
                .unsqueeze(0)
                .expand(voxels.size(0), -1, -1)
                .contiguous()
            )
            coords = self.coords_transform(coords / 50.0)
        elif self.pe_method == "gauss":
            coords = torch.stack(torch.where(mask))
            coords = (
                coords.transpose(0, 1)
                .unsqueeze(0)
                .expand(voxels.size(0), -1, -1)
                .contiguous()
            )
            encoding = self.coords_encoding(coords)
            coords = self.coords_transform(encoding)
        else:
            raise

        roi_embeds = []
        for roi_name, roi_embeddings in self.roi_embeds.items():
            roi = getattr(self, f"roi_{roi_name}_{subject}")
            region = roi[mask]
            roi_embeds.append(roi_embeddings[region])
        roi_embeds = torch.cat(roi_embeds, dim=-1).unsqueeze(0).expand(B, -1, -1)

        keys = self.region_feature_project(torch.cat([coords, roi_embeds], dim=-1))

        x = self.neuro_informed_attn(voxels, keys)

        x = self.neuro_informed_attn_post(x)
        residual = x
        for res_block in range(self.n_mlp_layers):
            x = self.mlp[res_block](x)
            x += residual
            residual = x
        x = x.reshape(len(x), -1)
        x = self.head(x)
        x = x.reshape(voxels.size(0), self.n_fmri_tokens, -1)
        return x

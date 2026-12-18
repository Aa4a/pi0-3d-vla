"""The unified pi0-style transformer with a mask head and an instruction head.

Token layout (one sequence per clip):

    [ video latent tokens (Nv) | mask queries (Nm) | instruction tokens (L) ]

All three parts live in a shared Transformer.  See
``transformer.build_structured_attention_mask`` for who may attend to whom.
The VAE is only an encoder here; its decoder is used when pretraining the VAE
separately (and is ignored by the VLA objective).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .refiner import FrameMaskRefiner
from .transformer import RMSNorm, TransformerBlock, build_structured_attention_mask
from .vae import TinyCausalVAE
from .vocab import Vocab


class Pi0VideoVLA(nn.Module):
    """Video-to-(target-space mask, language instruction) model.

    Args:
        config: model + tiny-VAE configuration. ``config.vocab_size`` is filled
            from ``vocab`` when it is 0.
        vocab: word-level vocabulary (the synthetic task uses ``toy_vocab()``).
        vae: optional encoder backend with ``encode(video)``, ``latent_channels``
            and ``latent_shape(T,H,W)``.  Defaults to :class:`TinyCausalVAE`.
            For a pretrained Wan2.1 VAE pass a
            :class:`pi0_3d_vla.wan_adapter.WanVAEAdapter`.
    """

    def __init__(
        self,
        config: ModelConfig,
        vocab: Vocab,
        vae: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if config.vocab_size not in (0, len(vocab)):
            raise ValueError(
                f"config.vocab_size={config.vocab_size} does not match vocabulary size {len(vocab)}"
            )
        config.vocab_size = len(vocab)
        self.config = config
        self.vocab = vocab

        vae_module: nn.Module = vae if vae is not None else TinyCausalVAE(config.vae)
        if not hasattr(vae_module, "latent_shape") or not hasattr(vae_module, "encode"):
            raise TypeError("vae must provide encode(video), latent_shape(T,H,W) and latent_channels")
        latent_t, latent_h, latent_w = vae_module.latent_shape(
            config.max_frames, config.image_size, config.image_size
        )
        self.latent_t = int(latent_t)
        self.latent_h = int(latent_h)
        self.latent_w = int(latent_w)
        self.latent_channels = int(vae_module.latent_channels)
        self.n_video_tokens = self.latent_t * self.latent_h * self.latent_w
        self.temporal_mask = bool(config.temporal_mask)
        self.n_mask_slots = self.latent_t if self.temporal_mask else 1
        self.n_mask_tokens = self.n_mask_slots * self.latent_h * self.latent_w

        d = config.d_model
        self.video_proj = nn.Linear(self.latent_channels, d)
        self.video_pos_embed = nn.Parameter(torch.zeros(1, self.n_video_tokens, d))
        self.mask_queries = nn.Parameter(torch.zeros(1, self.n_mask_tokens, d))
        self.token_embedding = nn.Embedding(len(vocab), d, padding_idx=vocab.pad_id)
        self.instruction_pos_embed = nn.Parameter(
            torch.zeros(1, config.max_instruction_tokens, d)
        )
        self.prompt_conditioned = bool(config.prompt_conditioned)
        self.prompt_pos_embed: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, config.max_prompt_tokens, d))
            if self.prompt_conditioned
            else None
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=d,
                    n_heads=config.n_heads,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.norm = RMSNorm(d)
        self.mask_head = nn.Linear(d, 1)
        self.lm_head = nn.Linear(d, len(vocab), bias=False)
        self.frame_refiner: nn.Module | None = (
            FrameMaskRefiner() if config.temporal_refiner else None
        )

        self._init_trunk_weights()
        # Attach the VAE *after* initializing the trunk: self.apply would
        # otherwise re-initialize a pretrained external VAE's Linear layers.
        self.vae = vae_module

    def _init_trunk_weights(self) -> None:
        # At this point the VAE has not been attached yet, so apply() touches
        # only the newly created trunk/head modules.
        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.video_pos_embed, std=0.02)
        # Mask queries start near zero; cross-attention learns where to look.
        nn.init.normal_(self.mask_queries, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.instruction_pos_embed, std=0.02)
        if self.prompt_pos_embed is not None:
            nn.init.trunc_normal_(self.prompt_pos_embed, std=0.02)
        with torch.no_grad():
            self.token_embedding.weight[self.vocab.pad_id].zero_()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------ utils
    def set_vae_trainable(self, trainable: bool) -> None:
        for param in self.vae.parameters():
            param.requires_grad_(trainable)

    def num_parameters(self, *, trainable_only: bool = False) -> int:
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad or not trainable_only
        )

    def _encode_video(self, video: torch.Tensor) -> torch.Tensor:
        vae_trainable = any(p.requires_grad for p in self.vae.parameters())
        if vae_trainable:
            z = self.vae.encode(video)
        else:
            with torch.no_grad():
                z = self.vae.encode(video)
        expected = (self.latent_channels, self.latent_t, self.latent_h, self.latent_w)
        if tuple(z.shape[1:]) != expected:
            raise ValueError(
                f"VAE returned latents {tuple(z.shape)}; expected [B,{','.join(map(str, expected))}]"
            )
        return z

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        video: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        prompt_ids: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run the VLA.

        Args:
            video: float tensor [B, 3, T, H, W] in [-1, 1] with the fixed shape
                configured by ``ModelConfig`` (default 8x64x64).
            input_ids: long tensor [B, L] containing the instruction prefix.
                Training uses ``[BOS, w0, ..., w_{L-2}]`` and predicts the next
                tokens with the returned ``instruction_logits`` [B, L, V].
                In prompt-conditioned plan mode this is the timed plan prefix.
            prompt_ids: optional long tensor [B, P] for the natural-language
                task prompt (e.g. "pick up the red block").  Required when
                ``ModelConfig.prompt_conditioned`` is True.

        Returns:
            ``mask_logits`` [B, 1, H, W] by default (one mask for the last
            frame); with ``temporal_mask=True`` it is [B, T, 1, H, W] and
            ``slot_mask_logits`` [B, T', 1, H, W] is also returned.
            ``instruction_logits`` [B, L, vocab_size].
        """
        if video.ndim != 5 or video.shape[1] != 3:
            raise ValueError(f"video must be [B,3,T,H,W], got {tuple(video.shape)}")
        b, _, frames, height, width = video.shape
        cfg = self.config
        if (frames, height, width) != (cfg.max_frames, cfg.image_size, cfg.image_size):
            raise ValueError(
                "For this reference model the clip shape is fixed at "
                f"T={cfg.max_frames}, H=W={cfg.image_size}; got {frames}x{height}x{width}. "
                "Change ModelConfig and the dataset if you need another shape."
            )
        if input_ids.ndim != 2 or input_ids.shape[0] != b:
            raise ValueError("input_ids must be [B, L] with the same batch size as video")
        seq_len = input_ids.shape[1]
        if seq_len < 1 or seq_len > cfg.max_instruction_tokens:
            raise ValueError(
                f"instruction prefix length {seq_len} must be in [1, {cfg.max_instruction_tokens}]"
            )
        if self.prompt_conditioned and prompt_ids is None:
            raise ValueError("prompt_ids is required for a prompt-conditioned model")
        prompt_len = 0
        if prompt_ids is not None:
            if not self.prompt_conditioned:
                raise ValueError("prompt_ids given but config.prompt_conditioned is False")
            if prompt_ids.ndim != 2 or prompt_ids.shape[0] != b:
                raise ValueError(
                    "prompt_ids must be [B, P] with the same batch size as video"
                )
            prompt_len = prompt_ids.shape[1]
            if prompt_len < 1 or prompt_len > cfg.max_prompt_tokens:
                raise ValueError(
                    f"prompt length {prompt_len} must be in [1, {cfg.max_prompt_tokens}]"
                )

        z = self._encode_video(video)
        # [B, C, T', H', W'] -> [B, T'*H'*W', C], t-major / h / w order.
        video_tokens = self.video_proj(z.flatten(2).transpose(1, 2))
        video_tokens = video_tokens + self.video_pos_embed
        mask_tokens = self.mask_queries.expand(b, -1, -1)
        instruction_tokens = self.token_embedding(input_ids)
        instruction_tokens = instruction_tokens + self.instruction_pos_embed[:, :seq_len]

        parts = [video_tokens, mask_tokens, instruction_tokens]
        if prompt_ids is not None:
            prompt_tokens = self.token_embedding(prompt_ids)
            prompt_tokens = prompt_tokens + self.prompt_pos_embed[:, :prompt_len]
            parts.insert(0, prompt_tokens)
        x = torch.cat(tuple(parts), dim=1)
        attn_mask = build_structured_attention_mask(
            self.n_video_tokens, self.n_mask_tokens, seq_len,
            device=video.device, n_prompt=prompt_len,
        )
        for block in self.blocks:
            x = block(x, attn_mask)
        x = self.norm(x)

        video_end = prompt_len + self.n_video_tokens
        mask_end = video_end + self.n_mask_tokens
        mask_hidden = x[:, video_end:mask_end]
        instruction_hidden = x[:, mask_end:]

        flat_mask = self.mask_head(mask_hidden)  # [B, Nm, 1]
        instruction_logits = self.lm_head(instruction_hidden)
        slot_logits: torch.Tensor | None = None
        if self.temporal_mask:
            coarse_mask = flat_mask.reshape(
                b, self.n_mask_slots, 1, self.latent_h, self.latent_w
            )
            slot_logits = F.interpolate(
                coarse_mask.flatten(0, 1),
                size=(height, width), mode="bilinear", align_corners=False,
            ).reshape(b, self.n_mask_slots, 1, height, width)
            mask_logits = F.interpolate(
                slot_logits, size=(frames, height, width),
                mode="trilinear", align_corners=False,
            )
            if self.frame_refiner is not None:
                mask_logits = mask_logits + self.frame_refiner(video, mask_logits)
        else:
            coarse_mask = flat_mask.reshape(b, 1, self.latent_h, self.latent_w)
            mask_logits = F.interpolate(
                coarse_mask, size=(height, width), mode="bilinear", align_corners=False
            )
        out: dict[str, torch.Tensor] = {
            "mask_logits": mask_logits,
            "instruction_logits": instruction_logits,
        }
        if slot_logits is not None:
            out["slot_mask_logits"] = slot_logits
        if return_aux:
            out["latents"] = z
            out["video_tokens"] = video_tokens
        return out

    # --------------------------------------------------------------- decoding
    @torch.no_grad()
    def generate(
        self,
        video: torch.Tensor,
        max_new_tokens: int | None = None,
        *,
        prompt_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Greedy autoregressive instruction/plan decoding + mask prediction.

        The mask is produced on every forward pass and is independent of the
        generated instruction/plan (mask queries cannot attend to instruction
        tokens), so the returned ``mask_logits`` from the final pass is also
        the first pass's mask.

        Args:
            video: [B,3,T,H,W].
            max_new_tokens: defaults to the largest prefix the position table
                allows (``max_instruction_tokens - 1``, including EOS).
            prompt_ids: optional [B,P] natural-language prompt.  Required for
                a model configured with ``prompt_conditioned=True``.

        Returns:
            ``mask_logits`` [B,1,H,W] (or [B,T,1,H,W] with
            ``temporal_mask=True``), ``instruction_ids`` [B,N] (generated
            tokens, EOS included when generated), ``finished`` [B] bool.
        """
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if prompt_ids is not None and prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        allowed = self.config.max_instruction_tokens - 1
        if max_new_tokens is None:
            max_new_tokens = allowed
        if max_new_tokens < 1 or max_new_tokens > allowed:
            raise ValueError(f"max_new_tokens must be in [1, {allowed}]")

        was_training = self.training
        self.eval()
        try:
            b = video.shape[0]
            device = video.device
            ids = torch.full(
                (b, 1), self.vocab.bos_id, dtype=torch.long, device=device
            )
            finished = torch.zeros(b, dtype=torch.bool, device=device)
            last_out: dict[str, torch.Tensor] | None = None
            for _ in range(max_new_tokens):
                last_out = self.forward(video, ids, prompt_ids=prompt_ids)
                logits = last_out["instruction_logits"][:, -1, :].clone()
                # Special tokens are never generation targets (EOS is handled
                # separately below).  <pad> is a trainer-only artifact.
                for special_id in (
                    self.vocab.pad_id,
                    self.vocab.bos_id,
                    self.vocab.unk_id,
                ):
                    logits[:, special_id] = float("-inf")
                next_ids = logits.argmax(dim=-1)
                eos = torch.full_like(next_ids, self.vocab.eos_id)
                next_ids = torch.where(finished, eos, next_ids)
                ids = torch.cat((ids, next_ids.unsqueeze(1)), dim=1)
                finished = finished | next_ids.eq(self.vocab.eos_id)
                if bool(finished.all()):
                    break
            assert last_out is not None
            return {
                "mask_logits": last_out["mask_logits"],
                "instruction_ids": ids[:, 1:],
                "finished": finished,
            }
        finally:
            self.train(was_training)

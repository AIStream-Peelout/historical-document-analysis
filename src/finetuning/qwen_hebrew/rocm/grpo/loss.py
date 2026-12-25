"""Numerically stable float32 GRPO surrogate + Schulman k3 KL loss for causal VLMs."""

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def sequence_token_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities on unmasked response positions in float32.

    Applies the standard causal-LM next-token shift (``logits[:, :-1]`` predicts
    ``labels[:, 1:]``) and computes ``log_softmax`` in float32 so KL divergence never
    suffers from bf16 underflow or sign flips.

    :param logits: Model output logits of shape ``(B, T, V)``.
    :type logits: torch.Tensor
    :param labels: Target token IDs of shape ``(B, T)`` with prompt/pad positions set to ``-100``.
    :type labels: torch.Tensor
    :return: Tuple ``(token_logprobs, response_mask)`` each of shape ``(B, T - 1)``.
    :rtype: Tuple[torch.Tensor, torch.Tensor]
    :raises ValueError: If ``logits`` and ``labels`` have incompatible shapes.
    """
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError(f"Expected logits (B,T,V) and labels (B,T), got {logits.shape} and {labels.shape}")
    if logits.shape[:2] != labels.shape:
        raise ValueError(f"Batch/seq mismatch: logits {logits.shape[:2]} vs labels {labels.shape}")

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    response_mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)

    log_probs_vocab = F.log_softmax(shift_logits, dim=-1)
    token_logprobs = torch.gather(
        log_probs_vocab, dim=-1, index=safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    token_logprobs = token_logprobs * response_mask.to(token_logprobs.dtype)
    return token_logprobs, response_mask


def schulman_k3_kl(
    logp_policy: torch.Tensor,
    logp_ref: torch.Tensor,
) -> torch.Tensor:
    """Compute the exact non-negative Schulman k3 per-token KL estimator.

    Uses ``exp(log_ref - log_pol) - (log_ref - log_pol) - 1 >= 0``, clamped safely to
    prevent overflow on extreme off-policy tokens.

    :param logp_policy: Policy token log-probabilities (float32).
    :type logp_policy: torch.Tensor
    :param logp_ref: Reference policy token log-probabilities (float32, detached).
    :type logp_ref: torch.Tensor
    :return: Per-token non-negative KL divergence tensor of the same shape.
    :rtype: torch.Tensor
    """
    log_ratio = (logp_ref.detach() - logp_policy).clamp(min=-20.0, max=20.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_rollout_loss(
    logp_policy: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    response_mask: torch.Tensor,
    advantage: float,
    *,
    kl_beta: float = 0.04,
    clip_eps: float = 0.20,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute token-mean clipped GRPO surrogate loss plus Schulman KL regularization.

    :param logp_policy: Current policy token log-probabilities ``(B, T-1)``.
    :type logp_policy: torch.Tensor
    :param logp_old: Behavior/rollout policy token log-probabilities ``(B, T-1)`` (detached).
    :type logp_old: torch.Tensor
    :param logp_ref: Frozen Arm 3 reference token log-probabilities ``(B, T-1)`` (detached).
    :type logp_ref: torch.Tensor
    :param response_mask: Boolean mask of response tokens ``(B, T-1)``.
    :type response_mask: torch.Tensor
    :param advantage: Group-normalized scalar advantage for this rollout.
    :type advantage: float
    :param kl_beta: Weight on the KL divergence term.
    :type kl_beta: float
    :param clip_eps: Symmetric PPO/GRPO clipping epsilon.
    :type clip_eps: float
    :return: Tuple ``(scalar_loss, diagnostics_dict)``.
    :rtype: Tuple[torch.Tensor, Dict[str, float]]
    :raises ValueError: If ``response_mask`` has zero active tokens.
    """
    mask_f = response_mask.float()
    n_tokens = mask_f.sum()
    if float(n_tokens.item()) <= 0.0:
        raise ValueError("GRPO rollout has zero unmasked response tokens")

    log_ratio = (logp_policy - logp_old.detach()).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    adv = torch.tensor(float(advantage), dtype=torch.float32, device=logp_policy.device)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_per_tok = -torch.minimum(surr1, surr2)

    kl_per_tok = schulman_k3_kl(logp_policy, logp_ref)
    total_per_tok = pg_per_tok + float(kl_beta) * kl_per_tok

    loss = (total_per_tok * mask_f).sum() / n_tokens

    with torch.no_grad():
        mean_pg = float(((pg_per_tok * mask_f).sum() / n_tokens).item())
        mean_kl = float(((kl_per_tok * mask_f).sum() / n_tokens).item())
        mean_ratio = float(((ratio * mask_f).sum() / n_tokens).item())
        is_clipped = ((ratio - clipped_ratio).abs() > 1e-6).float()
        clip_frac = float(((is_clipped * mask_f).sum() / n_tokens).item())

    return loss, {
        "loss": float(loss.detach().item()),
        "pg_loss": mean_pg,
        "kl": mean_kl,
        "mean_ratio": mean_ratio,
        "clip_frac": clip_frac,
        "n_tokens": float(n_tokens.item()),
    }

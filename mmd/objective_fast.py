"""TinyGSM MMD with G candidates of B sequences per prompt."""

import torch

from mmd.objective import FeatureReward


_MAX_KERNEL_ELEMENTS = 1 << 27  # 512 MiB in FP32


def _unique_sequences(tokens, owners):
    # Hashing must not advance the sampling RNG.
    generator = torch.Generator().manual_seed(0x5EED)
    weights = torch.randint(-(1 << 62), 1 << 62, (tokens.shape[1] + 1,), generator=generator)
    weights = (2 * weights + 1).to(tokens.device)
    keys = (tokens * weights[1:]).sum(-1) + owners * weights[0]
    unique, inverse = torch.unique(keys, return_inverse=True)
    order = torch.arange(len(tokens), device=tokens.device)
    if len(unique) == len(tokens):
        return order, order
    representatives = torch.empty_like(unique).scatter_(0, inverse, order)
    restored = representatives[inverse]
    if not torch.equal(tokens[restored], tokens) or not torch.equal(owners[restored], owners):
        return order, order
    return representatives, inverse


class FastFeatureReward(FeatureReward):
    """Share real features across all G candidates."""

    def _candidate_features(self, real, samples, positions):
        draws, rows, length = samples.shape
        tokens = torch.cat([real, samples.transpose(0, 1).reshape(-1, length)])
        owners = torch.arange(rows, device=tokens.device)
        owners = torch.cat([owners, owners.repeat_interleave(draws)])
        unique, inverse = _unique_sequences(tokens, owners)
        # Keep rotary phases in FP32.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            hidden = self.features(tokens[unique])
        index = positions[owners[unique]].unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        features = hidden.gather(1, index).float()[inverse]
        return features[:rows], features[rows:].reshape(rows, draws, positions.shape[1], -1)

    def _weighted_kernel(self, left, right, left2, right2, weight_left, weight_right):
        kernel = torch.bmm(left, right.transpose(1, 2))
        kernel.mul_(-2).add_(left2[:, :, None]).add_(right2[:, None, :]).clamp_min_(0)
        kernel.mul_(-self.alpha).exp_()
        return kernel.mul_(weight_left[:, :, None]).mul_(weight_right[:, None, :])

    def _kernel_sums(self, real, fake, weight, group_size):
        """Return (N, G) kernel sums for real (N, L, D) and fake (N, G * B, L, D) features."""
        rows, total, width, dim = fake.shape
        draws = total // group_size
        fake2 = fake.square().sum(-1)
        kernel = self._weighted_kernel(
            real, fake.reshape(rows, total * width, dim), real.square().sum(-1),
            fake2.reshape(rows, total * width), weight, weight.repeat(1, total))
        cross = kernel.sum(1).reshape(rows, group_size, draws * width).sum(-1)
        del kernel

        fake = fake.reshape(rows * group_size, draws, width, dim)
        fake2 = fake2.reshape(rows * group_size, draws, width)
        weight = weight.repeat_interleave(group_size, 0)
        within = cross.new_zeros(rows * group_size)
        diagonal = torch.zeros_like(within)
        for i in range(draws):
            for j in range(i + 1, draws):
                kernel = self._weighted_kernel(fake[:, i], fake[:, j], fake2[:, i], fake2[:, j],
                                               weight, weight)
                if self.exclude_same_position:
                    # The logged surrogate still includes matching positions.
                    same = kernel.diagonal(dim1=1, dim2=2)
                    diagonal.add_(same.sum(-1), alpha=2)
                    same.zero_()
                within.add_(kernel.sum((1, 2)), alpha=2)
        return cross, within.view_as(cross), diagonal.view_as(cross)

    @torch.no_grad()
    def score_candidates(self, x0, samples, selected, group_size):
        """Return rewards, active prompts and the Eq. 6 surrogate for logging."""
        total = samples.shape[0]
        draws = total // group_size
        if draws < 2 or total != draws * group_size:
            raise ValueError('Each candidate needs at least two sampled sequences')
        counts = selected.sum(-1)
        active = counts >= (2 if self.exclude_same_position else 1)
        rewards = torch.zeros(len(x0), group_size, device=x0.device)
        surrogate = torch.zeros_like(rewards)
        rows = counts.nonzero().flatten()
        if rows.numel() == 0:
            return rewards, active, surrogate

        width = int(counts.max())
        positions = selected[rows].byte().argsort(dim=-1, descending=True, stable=True)[:, :width]
        count = counts[rows, None].float()
        weight = (torch.arange(width, device=x0.device) < count).float()
        real, fake = self._candidate_features(x0[rows], samples[:, rows], positions)
        chunk = max(1, _MAX_KERNEL_ELEMENTS // (total * width * width))
        with torch.autocast(device_type=x0.device.type, enabled=False):
            for start in range(0, len(rows), chunk):
                part = slice(start, start + chunk)
                ids = rows[part]
                cross, within, diagonal = self._kernel_sums(
                    real[part], fake[part], weight[part], group_size)
                n = count[part]
                pairs = n * (n - 1) if self.exclude_same_position else n.square()
                attraction = 2 * cross / (draws * n.square())
                reward = attraction - within / (draws * (draws - 1) * pairs).clamp_min(1)
                rewards[ids] = reward.masked_fill(~active[ids, None], 0)
                surrogate[ids] = (within + diagonal) / (draws * (draws - 1) * n.square()) - attraction
        return rewards, active, surrogate


def reinforce_loss_fast(log_probs, x0, selected, reward_fn, *, group_size, draws_per_candidate,
                        average_candidates):
    """Grouped REINFORCE on masked answer positions only, including the first EOS."""
    if group_size < 1 or draws_per_candidate < 2:
        raise ValueError('TinyGSM MMD requires G >= 1 and B >= 2')
    positions = selected.nonzero(as_tuple=True)
    if log_probs.ndim != 2 or len(log_probs) != len(positions[0]):
        raise ValueError('Expected one row of log probabilities per selected position')
    if len(log_probs) == 0:
        zero = log_probs.sum() * 0
        metrics = ('mmd/reward', 'reward_count', 'mmd/advantage_absmean', 'mmd/paper_surrogate')
        return zero, dict.fromkeys(metrics, zero.detach())

    total = group_size * draws_per_candidate
    with torch.no_grad():
        draws = torch.multinomial(log_probs.float().exp(), total, replacement=True)
        tokens = x0.unsqueeze(-1).repeat(1, 1, total)
        tokens[positions] = draws
        rewards, active, surrogate = reward_fn.score_candidates(
            x0, tokens.permute(2, 0, 1), selected, group_size)
        advantages = rewards
        if group_size > 1:
            advantages = rewards - (rewards.sum(-1, keepdim=True) - rewards) / (group_size - 1)

    sampled = log_probs.new_zeros(*x0.shape, total)
    sampled[positions] = log_probs.gather(-1, draws)
    sequence_logp = sampled.sum(1).reshape(-1, group_size, draws_per_candidate).sum(-1)
    denominator = selected.sum() * (group_size if average_candidates else 1) * draws_per_candidate
    loss = -(advantages * sequence_logp).sum() / denominator
    reward_count = active.sum()
    return loss, {
        'mmd/reward': rewards.sum() / (reward_count * group_size).clamp_min(1),
        'reward_count': reward_count,
        'mmd/advantage_absmean': advantages.abs().mean(),
        'mmd/paper_surrogate': surrogate.sum() / (selected.any(-1).sum() * group_size),
    }

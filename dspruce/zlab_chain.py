"""The DSpruce chain inside z-lab's own DFlash decode loop (a minimal reference; the measured decoders are
dspruce.tree and dspruce.pipe).

`spec_generate_chain` is a copy of DFlashDraftModel.spec_generate (z-lab modeling_dflash.py, kept in dflash_model.py)
with one change: when `rf` (a dspruce.serial.SerialDraft) is given, the block's drafts come from the DSpruce head on the
body's slot states instead of `sample(draft_logits)`.  Everything else (caches, verification, acceptance rule, stop
check) is z-lab's code line for line, so DFlash and the DSpruce chain differ only in that line; with rf=None the copy
reproduces the original exactly.  z-lab drafts greedily at every temperature; the DSpruce head does the same.
`_sample` and `_extract` are z-lab's helpers, shared with the other decoders."""
from __future__ import annotations

import torch
from transformers import DynamicCache


def _sample(logits, temperature=0.0):
    # z-lab's `sample` (modeling_dflash.py), unchanged
    if temperature < 1e-5:
        return torch.argmax(logits, dim=-1)
    bsz, seq_len, vocab_size = logits.shape
    logits = logits.view(-1, vocab_size)
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).view(bsz, seq_len)


def _extract(hidden_states, layer_ids):
    # z-lab's `extract_context_feature`, unchanged
    return torch.cat([hidden_states[i + 1] for i in layer_ids], dim=-1)


@torch.inference_mode()
def spec_generate_chain(self, target, input_ids, mask_token_id, max_new_tokens, stop_token_ids, temperature, rf=None,
                        stats=None):
    """stats (dict, optional; adds host syncs): 'accept' per-round tokens per call; with DSpruce chain drafts also
    'drafts', 'tail_drafts' (drafts off the shortlist) and 'tail_accepted' (of those, accepted)."""
    self.eval()
    target.eval()
    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    block_size = self.block_size
    output_ids = torch.full((1, max_length + block_size), mask_token_id, dtype=torch.long, device=target.device)
    position_ids = torch.arange(output_ids.shape[1], device=target.device).unsqueeze(0)

    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()

    # Prefill stage
    output = target(input_ids, position_ids=position_ids[:, :num_input_tokens], past_key_values=past_key_values_target,
                    use_cache=True, logits_to_keep=1, output_hidden_states=True)

    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens:num_input_tokens + 1] = _sample(output.logits, temperature)
    target_hidden = _extract(output.hidden_states, self.target_layer_ids)

    # Decode stage
    acceptance_lengths = []
    start = input_ids.shape[1]
    sl = None
    while start < max_length:
        block_output_ids = output_ids[:, start: start + block_size].clone()
        block_position_ids = position_ids[:, start: start + block_size]
        noise_embedding = target.model.embed_tokens(block_output_ids)
        h = self(target_hidden=target_hidden, noise_embedding=noise_embedding,
                 position_ids=position_ids[:, past_key_values_draft.get_seq_length(): start + block_size],
                 past_key_values=past_key_values_draft, use_cache=True, is_causal=False)[:, -block_size + 1:, :]
        draft_logits = target.lm_head(h)
        past_key_values_draft.crop(start)
        if rf is None:
            block_output_ids[:, 1:] = _sample(draft_logits)
        else:                                             # the one change: DSpruce drafts (greedy, as z-lab drafts)
            d, _, sl = rf(h[0], draft_logits[0].float(), block_output_ids[0, 0], 0.0, None)
            block_output_ids[0, 1:] = d
            if stats is not None and sl is not None:
                off_sl = ~(d[:, None] == sl).any(-1)                      # [K] drafts that came from off the shortlist

        output = target(block_output_ids, position_ids=block_position_ids, past_key_values=past_key_values_target,
                        use_cache=True, output_hidden_states=True)

        posterior = _sample(output.logits, temperature)
        acceptance_length = (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        output_ids[:, start: start + acceptance_length + 1] = block_output_ids[:, : acceptance_length + 1]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1
        past_key_values_target.crop(start)
        target_hidden = _extract(output.hidden_states, self.target_layer_ids)[:, :acceptance_length + 1, :]
        acceptance_lengths.append(acceptance_length + 1)
        if stats is not None:
            stats.setdefault("accept", []).append(acceptance_length + 1)
            if rf is not None and sl is not None:
                stats["drafts"] = stats.get("drafts", 0) + int(off_sl.numel())
                stats["tail_drafts"] = stats.get("tail_drafts", 0) + int(off_sl.sum())
                stats["tail_accepted"] = stats.get("tail_accepted", 0) + int(off_sl[:acceptance_length].sum())
        if stop_token_ids is not None and any(
                stop_token_id in output_ids[:, num_input_tokens:] for stop_token_id in stop_token_ids):
            break
    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    if stop_token_ids is not None:
        stop_token_ids = torch.tensor(stop_token_ids, device=output_ids.device)
        stop_token_indices = torch.isin(output_ids[0][num_input_tokens:], stop_token_ids).nonzero(as_tuple=True)[0]
        if stop_token_indices.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + stop_token_indices[0] + 1]

    return output_ids

import torch
import torch.nn as nn
from belief_propagation.BP_utils import BP_countcorrect_upward


def hierarhical_copies(samples, dataset, num_layers, tuple_size):
    """
    Check if substrings of the generated data are copies of the training set.
    """

    d = dataset.shape[2]
    # num_layers = 2
    # tuple_size = 2

    hierarchical_copies = {}
    for layer in range(1, num_layers + 1):
        size_string = tuple_size ** layer
        num_strings = d // size_string

        sample_strings = samples.reshape(samples.shape[0], samples.shape[1], num_strings, size_string)
        train_strings = dataset.reshape(dataset.shape[0], dataset.shape[1], num_strings, size_string)
        sample_strings = sample_strings.permute(2, 0, 1, 3).reshape(num_strings, samples.shape[0],
                                                                    -1)  # (num_strings, B, v*string_size)
        train_strings = train_strings.permute(2, 0, 1, 3).reshape(num_strings, dataset.shape[0],
                                                                  -1)  # (num_strings, P, v*string_size)
        frac_copies = (torch.einsum("aik, ajk -> aij", sample_strings, train_strings) == size_string).sum(dim=(2))
        frac_copies = (
                    frac_copies > 0).int()  # (num_strings, B). It takes into account that a given string can appear in many training points
        frac_copies = frac_copies.sum(-1) / samples.shape[0]  # (num_strings,)
        hierarchical_copies[layer] = frac_copies.cpu()

    hierarchical_copies = {num_layers - key: hierarchical_copies[key] for key in hierarchical_copies.keys()}
    hierarchical_copies = dict(sorted(hierarchical_copies.items()))

    return hierarchical_copies


def compare_with_trainset(trainset, samples):
    """
    Check if the generated data is consistent with the rules.

    Args:
        trainset (torch.Tensor): dataset used for training. Shape (P, v, d)
        samples (torch.Tensor): generated samples. Shape (B, v, d)

    Returns:
        frac_copies (float): fraction of samples that are copies of the training set.
        mem_indices (torch.Tensor): indices of elements of the training set that have been generated.
    """
    # samples = torch.argmax(samples, dim=1).reshape(samples.shape[0], -1)
    # dataset = dataset.argmax(dim=1).reshape(dataset.shape[0], -1)
    # hamming = (samples != dataset).float().mean()

    d = trainset.shape[2]

    # print(samples.argmax(1)[:10])

    samples = samples.reshape(samples.shape[0], -1)  # B, v*d
    trainset = trainset.reshape(trainset.shape[0], -1)  # P, v*d

    matches = (samples @ trainset.T == d)
    frac_copies = matches.any(dim=1).float().mean()

    # training samples that are memorized by at least one generated sample
    mem_mask = matches.any(dim=0)
    mem_indices = torch.where(mem_mask)[0]

    return frac_copies.item(), mem_indices.cpu()


def compute_d3pm_loss_per_time(n_windows, points_per_window, model, x0, bp=False):
    with torch.no_grad():
        model.eval()

        time_losses = {}
        for time_window in range(n_windows):
            n_trajectories = points_per_window
            v, d = x0.shape[1], x0.shape[2]
            x = (
                x0.unsqueeze(1)
                .repeat(1, n_trajectories, 1, 1)
                .view(-1, v, d)
                .to(x0.device)
            )
            B = x.shape[0]
            _ts = torch.randint(
                model.n_T // n_windows * time_window,
                model.n_T // n_windows * (time_window + 1),
                (B,),
            ).to(x.device)

            proba = model.alphabar_t[_ts, None, None] * x + (
                    1 - model.alphabar_t[_ts, None, None]
            ) / v * torch.ones_like(x)
            proba = proba.permute(0, 2, 1).reshape(-1, v)

            x_t = torch.multinomial(proba, num_samples=1)
            x_t = nn.functional.one_hot(x_t, v)
            x_t = x_t.reshape(-1, d, v).permute(0, 2, 1)

            if model.model_type == "start":
                if not bp:
                    true_p = model.proba_posterior_t_1(x_t, _ts, x)
                else:
                    nu_up_L = model.proba_posterior_0_t(x_t, _ts)  # B, v, d
                    nu_up_L = nu_up_L.permute(1, 0, 2)  # v, B, d
                    nu_up_L = nu_up_L.flatten(start_dim=1)  # v, B*d
                    marginals = bp.run_BP_from_upward_messages(nu_up_L)  # v, B*d
                    L = max(marginals.keys())
                    mean_x0_t = marginals[L]  # v, B*d
                    mean_x0_t = mean_x0_t.reshape(v, B, d)
                    mean_x0_t = mean_x0_t.permute(1, 0, 2)  # B, v, d
                    true_p = model.proba_posterior_t_1(x_t, _ts, mean_x0_t)  # B, v, d
                true_p = true_p.permute(0, 2, 1).reshape(-1, true_p.shape[1])  # B*d, v
                true_p = true_p / true_p.sum(1, keepdim=True)
                model_p = model.proba_posterior_t_1(
                    x_t, _ts, model.readout(model.model(x_t, _ts / model.n_T))
                )  # B, v, d
                model_p = model_p.permute(0, 2, 1).reshape(-1, model_p.shape[1])  # B*d, v
                model_p = model_p / model_p.sum(1, keepdim=True)
                log_model_p = torch.log(model_p + 1e-8)
                log_true_p = torch.log(true_p + 1e-8)
                t_loss = (true_p * (log_true_p - log_model_p)).sum() / model_p.shape[0]
                time_losses[time_window] = t_loss.item()

            else:

                raise NotImplementedError

        return time_losses


def check_rules(samples, bp, trainset):
    """
    Check if the generated data is consistent with the rules.

    Args:
        samples (torch.Tensor): generated samples in one-hot encoding. Shape (B, v, d)
        bp (BP object): belief propagation object

    Returns:
        frac_correct (float): fraction of samples that are consistent with the rules.
        frac_valid_per_layer (dict): fraction of samples that are consistent with the rules for every layer.
    """

    x = torch.argmax(samples, dim=1)  # B, d
    frac_valid_per_layer, compatible_positions = BP_countcorrect_upward(x, bp)
    frac_valid = frac_valid_per_layer[0].item()

    # sort according to indices
    frac_valid_per_layer = {k: v.cpu() for k, v in sorted(frac_valid_per_layer.items())}
    compatible_positions = {k: v.cpu() for k, v in sorted(compatible_positions.items())}

    total_valid_per_rule_layer, total_mem_per_rule_layer = process_sample_tuples(trainset, samples, compatible_positions,
                                                                                 bp.s, bp.m * bp.v, bp.L)

    return frac_valid, frac_valid_per_layer, total_valid_per_rule_layer, total_mem_per_rule_layer


def get_tuples_in_dataset(dataset, test_layer, tuple_size, L):
    d = dataset.shape[2]
    v = dataset.shape[1]

    size_string = tuple_size ** (L - test_layer)
    num_strings = d // size_string

    trainset = dataset.reshape(dataset.shape[0], v, num_strings, size_string)
    trainset = trainset.permute(0, 2, 1, 3).reshape(-1, v, size_string)

    flat_trainset = trainset.reshape(trainset.shape[0], -1)
    unique_substrings, counts = torch.unique(flat_trainset, dim=0, return_counts=True)

    return unique_substrings.reshape(unique_substrings.shape[0], -1, size_string), counts


def get_rule_tuples(coords, samples, test_layer, tuple_size, L):
    """
    Creates a dict with key rule_idx and value all valid tuples at test_layer
    Returns:
    dict[rule_id] -> list of Torch tensors (tuples for each rule)
    """

    rule_dict = {}

    for rule_idx, batch_idx, pos_idx in coords:
        rule_idx, batch_idx, pos_idx = rule_idx.item(), batch_idx.item(), pos_idx.item()
        # get tuples from samples relevant to rule_idx
        datapoint = samples[batch_idx]
        tuples_datapoint = datapoint.reshape(datapoint.shape[0], -1, tuple_size ** (L - test_layer))
        relevant = tuples_datapoint[:, pos_idx]

        # leave empty if no tuples
        if rule_idx not in rule_dict:
            rule_dict[rule_idx] = []

        rule_dict[rule_idx].append(relevant.unsqueeze(0))
    return rule_dict


def compare_rows(input_samples, reference_samples):
    eq = (input_samples[:, None] == reference_samples[None, :])
    row_match = eq.all(dim=(2, 3))
    mask = row_match.any(dim=1)
    return mask.int()


def get_rule_tuple_stats(rule_dict, trainset_tuples, num_rules):
    """
    Finds the total number of valid and memorized tuples per rule
    Returns:
    val: torch Tensor, size (num_rules,)
    mem: torch Tensor, size (num_rules,)
    """

    val = torch.zeros((num_rules,))
    mem = torch.zeros(num_rules)

    for rule, tensors in rule_dict.items():
        collected = torch.cat(tensors, dim=0)
        mask = compare_rows(collected, trainset_tuples)

        val[rule] = collected.shape[0]
        mem[rule] = mask.sum().item()

    return val, mem


def process_sample_tuples(trainset, samples, compatible_positions, tuple_size, num_rules, L):
    '''
    Computes total valid and memorized tuples per rule at all levels of the hierarchy
    Returns:
    valid_tuples: dict, {level_idx: torch.Tensor}
    memorized_tuples: dict, {level_idx: torch.Tensor}
    '''
    valid_tuples = {}
    memorized_tuples = {}

    for test_layer, coords in compatible_positions.items():
        trainset_tuples, _ = get_tuples_in_dataset(trainset, test_layer, tuple_size, L)

        # collect rule tuples
        rule_dict = get_rule_tuples(coords, samples, test_layer, tuple_size, L)

        # compute stats
        val, mem = get_rule_tuple_stats(rule_dict, trainset_tuples, num_rules)
        valid_tuples[test_layer] = val
        memorized_tuples[test_layer] = mem

    return valid_tuples, memorized_tuples
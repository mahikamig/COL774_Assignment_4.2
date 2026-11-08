import ast
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

START = time.time()


PARAMS = {
    "seed": 0,
    "init": None,
    "batch": 128,
    "lr": 0.003,
    "momentum": 0.9,
    "cycles": 20,
    "shrink_epochs": 8,
    "ramp_epochs": 2,
    "s": 0.4,
    "lam_mult": {
        "head.5": 0.0,
        "features.Conv2d_2b_3x3": 2.0, "features.Conv2d_4a_3x3": 2.0,
        "features.Mixed_5b": 2.0, "features.Mixed_5c": 2.0, "features.Mixed_5d": 2.0,
        "features.Mixed_6a": 2.0, "features.Mixed_6b": 2.0, "features.Mixed_6c": 2.0,
    },
    "ft_epochs": 3,
    "ft_lr": 0.001,
    "stop_acc": 0.975,
    "backoff": 2,
    "final_ft_epochs": 6,
    "cleanup": True,
    "probe_n": 2048,
    "freeze_every": 250,
    "flip": True,
    "dropout": 0.0,
    "distill_alpha": 0.5,
    "distill_T": 2.0,
    "acc_target": 0.975,
    "recal_n": 8192,
    "calib_n": 32768,
    "calib_min_gain": 0.001,
    "max_hours": 11.0,
}


def parse_overrides(args):
    # key=value from the command line replaces the default
    for argument in args:
        key, value = argument.split("=", 1)
        if key not in PARAMS:
            sys.exit(f"unknown parameter {key}")
        try:
            PARAMS[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            PARAMS[key] = value          # plain strings, like a path


def load_npz(path, device):
    # images stay uint8 so the whole train set fits on the gpu
    with np.load(path) as f:
        images = torch.from_numpy(f["x"])
        labels = torch.from_numpy(f["y"].astype(np.float32))
    try:
        images = images.to(device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
    return images, labels.to(device)


def to_input(image_batch, device):
    # uint8 (n,128,128,3) -> float (n,3,128,128) in [0,1]
    return image_batch.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)


def get_weight_tensors(model):
    # only conv and linear weights count in K: (module name, block name, weight)
    return [(module_name, ".".join(module_name.split(".")[:2]), module.weight)
            for module_name, module in model.named_modules()
            if isinstance(module, (nn.Conv2d, nn.Linear))]


def conv_batchnorm_pairs(model):
    # every conv in the features is conv (no bias) -> bn -> relu
    return [(module.conv, module.bn) for module in model.modules()
            if hasattr(module, "conv") and hasattr(module, "bn")]


def count_nonzero_weights(weight_tensors):
    # K = non zero conv and linear weights, biases and bn not counted
    return sum(int(torch.count_nonzero(weight)) for _, _, weight in weight_tensors)


def block_table(weight_tensors):
    # non zero weights per block, same blocks as check_part_c.py
    block_counts = {}
    for _, block, weight in weight_tensors:
        nonzero, total = block_counts.get(block, (0, 0))
        block_counts[block] = (nonzero + int(torch.count_nonzero(weight)), total + weight.numel())
    return "\n".join(f"    {block:22s} {nonzero:>11,} / {total:>11,}"
                     for block, (nonzero, total) in block_counts.items())


@torch.no_grad()
def shrink_and_mask(weight_tensors, masks, shrink_per_step, scale, dead_batchnorms):
    ##shrinkage has to take place here
    for (_, _, weight), mask, shrink_amount in zip(weight_tensors, masks, shrink_per_step):
        threshold = shrink_amount * scale
        if threshold > 0:
            weight.copy_(weight.sign().mul_(weight.abs().sub_(threshold).clamp_(min=0)))
        # frozen weights stay exactly zero
        weight.masked_fill_(~mask, 0)
    # dead channels keep bn scale and shift at 0 so they give exactly 0
    for batchnorm, dead in dead_batchnorms:
        batchnorm.weight.masked_fill_(dead, 0)
        batchnorm.bias.masked_fill_(dead, 0)


@torch.no_grad()
def freeze(weight_tensors, masks, optimizer):
    ##freeze non bias weights simply
    for (_, _, weight), mask in zip(weight_tensors, masks):
        mask &= (weight != 0)
        # momentum of frozen weights is cleared too
        momentum_buffer = optimizer.state.get(weight, {}).get("momentum_buffer")
        if momentum_buffer is not None:
            momentum_buffer.masked_fill_(~mask, 0)


def prune_unused_weights(model, weight_tensors, images, indices, device, batch_size=64):
    # weight with exactly zero gradient on every probe image cant change f
    # (its input is always 0 or nobody reads its output) so it is removed
    model.eval()
    gradient_sums = [torch.zeros_like(weight) for _, _, weight in weight_tensors]
    for start in range(0, len(indices), batch_size):
        model.zero_grad(set_to_none=True)
        model(to_input(images[indices[start:start + batch_size].to(images.device)], device)).sum().backward()
        with torch.no_grad():
            for gradient_sum, (_, _, weight) in zip(gradient_sums, weight_tensors):
                gradient_sum.add_(weight.grad.abs())
    model.zero_grad(set_to_none=True)
    removed = 0
    with torch.no_grad():
        for gradient_sum, (_, _, weight) in zip(gradient_sums, weight_tensors):
            unused = (gradient_sum == 0) & (weight != 0)
            removed += int(unused.sum())
            weight.masked_fill_(unused, 0)
    return removed


@torch.no_grad()
def kill_dead_channels(conv_batchnorm, dead_channels):
    # channel with an all zero filter only gives a constant, so make its bn output exactly 0
    killed = 0
    for (conv, batchnorm), dead in zip(conv_batchnorm, dead_channels):
        newly_dead = (conv.weight.abs().amax(dim=(1, 2, 3)) == 0) & ~dead
        if newly_dead.any():
            dead |= newly_dead
            killed += int(newly_dead.sum())
            batchnorm.weight.masked_fill_(dead, 0)
            batchnorm.bias.masked_fill_(dead, 0)
    return killed


@torch.no_grad()
def fold_head(model):
    # unit with no inputs left just gives a constant
    # so add that constant to the next layer bias and remove the unit
    head = model.head
    folded = 0
    for layer, next_layer in ((head[0], head[3]), (head[3], head[5])):
        dead_units = layer.weight.abs().amax(dim=1) == 0
        outgoing = next_layer.weight[:, dead_units]
        folded += int((outgoing != 0).sum())
        next_layer.bias += outgoing @ torch.relu(layer.bias[dead_units])
        next_layer.weight[:, dead_units] = 0
    return folded


@torch.no_grad()
def mean_pooled_features(model, images, indices, device, batch_size=256):
    # average of the 2048 features going into the head (bn with batch statistics, like training)
    feature_sum = torch.zeros(2048, device=device)

    def add_features(module, inputs, output):
        feature_sum.add_(output.flatten(1).sum(0))   # returns None so the pool output is unchanged

    hook = model.pool.register_forward_hook(add_features)
    model.train()
    for start in range(0, len(indices), batch_size):
        model(to_input(images[indices[start:start + batch_size].to(images.device)], device))
    hook.remove()
    return feature_sum / len(indices)


@torch.no_grad()
def recalibrate_batchnorm(model, images, indices, device, batch_size=256):
    # bn running mean and var get stale after pruning, so measure them again (exact average)
    batchnorms = [module for module in model.modules() if isinstance(module, nn.BatchNorm2d)]
    saved_momentum = [batchnorm.momentum for batchnorm in batchnorms]
    for batchnorm in batchnorms:
        batchnorm.reset_running_stats()
        batchnorm.momentum = None
    model.train()
    for start in range(0, len(indices), batch_size):
        model(to_input(images[indices[start:start + batch_size].to(images.device)], device))
    for batchnorm, momentum in zip(batchnorms, saved_momentum):
        batchnorm.momentum = momentum


@torch.no_grad()
def calibrate_threshold(model, images, labels, indices, device, min_gain, batch_size=500):
    # move the threshold (through the head bias, not counted in K) to the value with
    # the best accuracy on train images, returns (shift, gain)
    model.eval()
    scores = torch.cat([model(to_input(images[indices[start:start + batch_size].to(images.device)],
                                       device)).float()
                        for start in range(0, len(indices), batch_size)])
    target_labels = labels[indices]
    order = torch.argsort(scores)
    scores, target_labels = scores[order], target_labels[order]
    count = len(target_labels)
    zero = torch.zeros(1, device=device)
    # correct[k] = right answers when the k smallest scores are called -1
    negatives_before = torch.cat([zero, torch.cumsum((target_labels < 0).float(), 0)])
    positives_before = torch.cat([zero, torch.cumsum((target_labels > 0).float(), 0)])
    correct = negatives_before + (target_labels > 0).sum() - positives_before
    current_index = int((scores < 0).sum())       # threshold right now is f = 0
    best_correct = correct.max()
    gain = float(best_correct - correct[current_index]) / count
    if gain < min_gain:
        return 0.0, gain
    best_indices = torch.nonzero(correct == best_correct).flatten()
    best_index = int(best_indices[torch.argmin((best_indices - current_index).abs())])  # closest to 0
    lower = float(scores[best_index - 1]) if best_index > 0 else float(scores[0]) - 1.0
    upper = float(scores[best_index]) if best_index < count else float(scores[-1]) + 1.0
    threshold = (lower + upper) / 2
    model.head[5].bias -= threshold                # scores become f - threshold
    return threshold, gain


@torch.no_grad()
def evaluate(model, images, labels, device, batch_size=500):
    # same as the grader: eval mode, float32, +1 where f >= 0
    model.eval()
    correct = 0
    for start in range(0, len(labels), batch_size):
        scores = model(to_input(images[start:start + batch_size], device)).float()
        correct += int((torch.where(scores >= 0, 1.0, -1.0) == labels[start:start + batch_size]).sum())
    return correct / len(labels)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    input_path, output_path = sys.argv[1], sys.argv[2]
    parse_overrides(sys.argv[3:])
    p = PARAMS
    os.makedirs(output_path, exist_ok=True)
    log_file = open(os.path.join(output_path, "train_log.txt"), "w")

    def log(message):
        # print it and also keep it in train_log.txt
        line = f"[{(time.time() - START) / 60:6.1f} min] {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log("params " + json.dumps(p))
    deadline = START + 3600 * p["max_hours"]
    device = "cuda"
    torch.manual_seed(p["seed"])
    np.random.seed(p["seed"])
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    sys.path.insert(0, input_path)
    from model import GenderInception
    model = GenderInception()
    model.load_state_dict(torch.load(os.path.join(input_path, "base_model.pt"), map_location="cpu"))
    model = model.to(device).to(memory_format=torch.channels_last)

    test_images, test_labels = load_npz(os.path.join(input_path, "public_test.npz"), device)
    train_images, train_labels = load_npz(os.path.join(input_path, "train.npz"), device)
    num_train, batch = train_images.shape[0], p["batch"]
    steps_per_epoch = num_train // batch
    log(f"train {tuple(train_images.shape)} on {train_images.device}, public_test {tuple(test_images.shape)}, "
        f"{steps_per_epoch} steps/epoch")

    # teacher = the dense base model, its score for every train image (as it is and flipped)
    teacher_scores = None
    if p["distill_alpha"] > 0:
        teacher_scores = torch.empty(num_train, 2, device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            model.eval()
            for start in range(0, num_train, 500):
                image_batch = to_input(train_images[start:start + 500], device)
                teacher_scores[start:start + 500, 0] = model(image_batch).float()
                teacher_scores[start:start + 500, 1] = model(image_batch.flip(3)).float()
        teacher_accuracy = float(((teacher_scores[:, 0] >= 0).float() * 2 - 1 == train_labels).float().mean())
        log(f"teacher scores computed: train accuracy {teacher_accuracy:.4f}, "
            f"mean |f| {teacher_scores.abs().mean().item():.2f}")

    model.head[2].p = p["dropout"]   # dropout after head.0, not a parameter so the state dict is the same

    weight_tensors = get_weight_tensors(model)
    # shrink per step for each tensor: s * (its mean |w| in base_model.pt) * block multiplier / steps
    shrink_per_step = [p["s"] * weight.abs().mean().item() * p["lam_mult"].get(block, 1.0) / steps_per_epoch
                       for _, block, weight in weight_tensors]
    if p["init"]:
        model.load_state_dict(torch.load(p["init"], map_location="cpu"))
        log(f"started from {p['init']}")
    masks = [weight != 0 for _, _, weight in weight_tensors]
    conv_batchnorm = conv_batchnorm_pairs(model)
    dead_channels = [torch.zeros(batchnorm.num_features, dtype=torch.bool, device=device)
                     for _, batchnorm in conv_batchnorm]
    dead_batchnorms = []          # (bn, dead mask) for the layers that have dead channels

    optimizer = torch.optim.SGD(model.parameters(), lr=p["lr"], momentum=p["momentum"])
    grad_scaler = torch.amp.GradScaler("cuda")
    fixed_order = torch.randperm(num_train, device=device)
    recal_indices = fixed_order[:p["recal_n"]]
    probe_indices = fixed_order[p["recal_n"]:p["recal_n"] + p["probe_n"]]
    calib_indices = fixed_order[-p["calib_n"]:] if p["calib_n"] else None
    output_file = os.path.join(output_path, "sparse_model.pt")
    best = {"K": None, "A": None, "epoch": None}
    state = {"gstep": 0, "epoch": 0, "timeout": False, "shrink_factor": 1.0}

    def cleanup():
        # cascade after every epoch, returns how many weights it removed
        nonlocal dead_batchnorms
        k_before = count_nonzero_weights(weight_tensors)
        head_layers = (model.head[0], model.head[3])
        empty_before = [layer.weight.abs().amax(dim=1) == 0 for layer in head_layers]
        features_before = mean_pooled_features(model, train_images, probe_indices, device)
        for _ in range(2):
            removed_by_gradient = prune_unused_weights(model, weight_tensors, train_images,
                                                       probe_indices, device)
            killed_channels = kill_dead_channels(conv_batchnorm, dead_channels)
            if removed_by_gradient == 0 and killed_channels == 0:
                break
        features_after = mean_pooled_features(model, train_images, probe_indices, device)
        with torch.no_grad():
            first_head = model.head[0]
            # head.0 bias takes the change in the average features
            first_head.bias += first_head.weight @ (features_before - features_after)
            # head units emptied just now were never used, so they give 0 and not relu(bias)
            for layer, was_empty in zip(head_layers, empty_before):
                layer.bias.masked_fill_((layer.weight.abs().amax(dim=1) == 0) & ~was_empty, 0)
        fold_head(model)
        freeze(weight_tensors, masks, optimizer)
        dead_batchnorms = [(batchnorm, dead) for (_, batchnorm), dead in zip(conv_batchnorm, dead_channels)
                           if dead.any()]
        return k_before - count_nonzero_weights(weight_tensors)

    def checkpoint():
        # fresh bn statistics and threshold, then accuracy on public test
        recalibrate_batchnorm(model, train_images, recal_indices, device)
        if calib_indices is not None:
            shift, gain = calibrate_threshold(model, train_images, train_labels, calib_indices, device,
                                              p["calib_min_gain"])
            if shift != 0.0:
                log(f"threshold calibrated: shift {shift:+.4f}, training accuracy +{gain:.4f}")
        A, K = evaluate(model, test_images, test_labels, device), count_nonzero_weights(weight_tensors)
        # smallest K wins, for the same K the higher accuracy wins
        saved = A >= p["acc_target"] and (best["K"] is None or K < best["K"]
                                          or (K == best["K"] and A > best["A"]))
        if saved:
            # new best: save files right away so nothing is lost if killed
            best.update(K=K, A=A, epoch=state["epoch"])
            torch.save({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()},
                       output_file)
        return A, K, saved

    def run_epoch(phase, phase_epoch, phase_epochs):
        # phase "shrink": phase_epoch counts all shrink epochs (for the ramp), "ft": 1..phase_epochs
        state["epoch"] += 1
        model.train()
        # shuffle rows every epoch
        perm = torch.randperm(num_train, device=device)
        loss_sum = torch.zeros((), device=device)
        num_correct = torch.zeros((), device=device)
        num_sv = torch.zeros((), device=device)
        # now we will do batch training
        for step in range(steps_per_epoch):
            # get learning rate: constant while shrinking, cosine while fine tuning
            if phase == "shrink":
                lr = p["lr"]
                scale = min(1.0, (phase_epoch - 1 + step / steps_per_epoch) / p["ramp_epochs"]) if p["ramp_epochs"] else 1.0
            else:
                # train only the non zero weights a bit more, no shrink
                lr = p["ft_lr"] * 0.5 * (1 + math.cos(math.pi * ((phase_epoch - 1) * steps_per_epoch + step)
                                                      / (phase_epochs * steps_per_epoch)))
                scale = 0.0
            for group in optimizer.param_groups:
                group["lr"] = lr

            idx = perm[step * batch:(step + 1) * batch]
            image_batch = to_input(train_images[idx.to(train_images.device)], device)
            label_batch = train_labels[idx]
            flip = torch.zeros(batch, dtype=torch.bool, device=device)
            if p["flip"]:
                flip = torch.rand(batch, device=device) < 0.5
                image_batch = torch.where(flip[:, None, None, None], image_batch.flip(3), image_batch)
            # forward pass
            with torch.autocast("cuda", dtype=torch.float16):
                scores = model(image_batch)
            margin = label_batch * scores.float()
            ##formula given in notes
            loss = torch.clamp(1 - margin, min=0).mean()
            if teacher_scores is not None:
                # distillation: also match the dense model's scores (logistic at temperature T)
                alpha, temperature = p["distill_alpha"], p["distill_T"]
                target = torch.sigmoid(teacher_scores[idx, flip.long()] / temperature)
                distill_loss = F.binary_cross_entropy_with_logits(scores.float() / temperature,
                                                                  target) * temperature * temperature
                loss = (1 - alpha) * loss + alpha * distill_loss

            # backward pass
            optimizer.zero_grad(set_to_none=True)
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            # frozen weights get no gradient
            for (_, _, weight), mask in zip(weight_tensors, masks):
                if weight.grad is not None:
                    weight.grad.masked_fill_(~mask, 0)
            # update weights
            grad_scaler.step(optimizer)
            grad_scaler.update()
            # shrink is lr * lambda, so it follows the learning rate
            shrink_and_mask(weight_tensors, masks, shrink_per_step,
                            scale * lr / p["lr"] * state["shrink_factor"], dead_batchnorms)

            loss_sum += loss.detach()
            num_correct += (margin > 0).sum()
            num_sv += (margin < 1).sum()
            state["gstep"] += 1
            if state["gstep"] % p["freeze_every"] == 0:
                freeze(weight_tensors, masks, optimizer)
            if step % 100 == 99 and time.time() > deadline:
                state["timeout"] = True
                break

        # end of epoch
        freeze(weight_tensors, masks, optimizer)
        removed = cleanup() if p["cleanup"] else 0
        A, K, saved = checkpoint()
        seen = (step + 1) * batch
        log(f"epoch {state['epoch']:3d} {phase:6s}{phase_epoch:3d}  lr={lr:.5f}  "
            f"loss={loss_sum.item() / (step + 1):.4f}  train_acc={num_correct.item() / seen:.4f}  "
            f"sv={num_sv.item() / seen:.3f}  cascade=-{removed:,}  A={A:.4f}  "
            f"K={K:,} ({K / 24373088:.2%})" + ("  saved" if saved else ""))
        return A

    # epoch 0
    if p["init"] and p["cleanup"]:
        log(f"cascade on the initial model removed {cleanup():,} weights")
    A, K, _ = checkpoint()
    log(f"epoch   0 start       A={A:.4f}  K={K:,}")

    def snapshot():
        # copy of everything needed to come back to this point (stays on the gpu)
        return ({key: value.detach().clone() for key, value in model.state_dict().items()},
                [mask.clone() for mask in masks], [dead.clone() for dead in dead_channels])

    def restore(saved_point):
        # go back to a snapshot, momentum starts again from zero
        nonlocal dead_batchnorms
        saved_state, saved_masks, saved_dead = saved_point
        model.load_state_dict(saved_state)
        for mask, saved_copy in zip(masks, saved_masks):
            mask.copy_(saved_copy)
        for dead, saved_copy in zip(dead_channels, saved_dead):
            dead.copy_(saved_copy)
        dead_batchnorms = [(batchnorm, dead) for (_, batchnorm), dead in zip(conv_batchnorm, dead_channels)
                           if dead.any()]
        for optimizer_state in optimizer.state.values():
            momentum_buffer = optimizer_state.get("momentum_buffer")
            if momentum_buffer is not None:
                momentum_buffer.zero_()

    # now need to train the loop
    # cycles of shrink + fine tune; if a cycle ends below stop_acc go back to the
    # last good model and keep going with half the shrink
    last_good = snapshot()
    retries = 0
    shrink_epoch = 0
    for cycle in range(1, p["cycles"] + 1):
        for _ in range(p["shrink_epochs"]):
            shrink_epoch += 1
            A = run_epoch("shrink", shrink_epoch, 0)
            if state["timeout"]:
                break
        for ft_epoch in range(1, p["ft_epochs"] + 1):
            if state["timeout"]:
                break
            A = run_epoch("ft", ft_epoch, p["ft_epochs"])
        log(f"after cycle {cycle}: A={A:.4f}  K={count_nonzero_weights(weight_tensors):,}  "
            f"shrink x{state['shrink_factor']}\n" + block_table(weight_tensors))
        if state["timeout"]:
            log("time budget reached")
            break
        if A >= p["stop_acc"]:
            last_good = snapshot()
        elif retries < p["backoff"]:
            retries += 1
            state["shrink_factor"] *= 0.5
            restore(last_good)
            log(f"cycle {cycle} ended below stop_acc={p['stop_acc']}: back to the last passing "
                f"model (K={count_nonzero_weights(weight_tensors):,}), shrink x{state['shrink_factor']} from now on")
        else:
            log(f"cycle {cycle} ended below stop_acc={p['stop_acc']} after {retries} retries: "
                f"no more shrinking")
            break

    # fine tune the last (sparsest) model a bit more
    for ft_epoch in range(1, p["final_ft_epochs"] + 1):
        if state["timeout"]:
            break
        run_epoch("ft", ft_epoch, p["final_ft_epochs"])

    log("final:\n" + block_table(weight_tensors))
    log(f"best saved model: epoch {best['epoch']}, A={best['A']:.4f}, K={best['K']:,} -> {output_file}")


if __name__ == "__main__":
    main()
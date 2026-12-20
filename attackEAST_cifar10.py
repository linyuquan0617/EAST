
from __future__ import print_function
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.autograd import Variable
import torch.optim as optim
from torchvision import datasets, transforms

import data
from models.wideresnet import *
from models.preact_resnet import *
from models.normalize import Normalize
from models.resnet import ResNet18
import autoattack
import numpy as np
import tqdm

cifar10_mean = (0.0, 0.0, 0.0)
cifar10_std = (1.0, 1.0, 1.0)
mu = torch.tensor(cifar10_mean).view(3, 1, 1)
std = torch.tensor(cifar10_std).view(3, 1, 1)

upper_limit = ((1 - mu) / std)
lower_limit = ((0 - mu) / std)

def clamp(X, lower_limit, upper_limit):
    return torch.max(torch.min(X, upper_limit), lower_limit)
def normalize(X):
    return (X - mu.to(X.device)) / std.to(X.device)

def attack_pgd(model, X, y, epsilon, alpha, attack_iters, restarts):
    epsilon = epsilon.to(X.device)
    alpha = alpha.to(X.device)
    input_lower_limit = lower_limit.to(X.device)
    input_upper_limit = upper_limit.to(X.device)
    max_loss = torch.zeros(y.shape[0], device=X.device)
    max_delta = torch.zeros_like(X)
    for zz in range(restarts):
        delta = torch.zeros_like(X)
        for i in range(len(epsilon)):
            delta[:, i, :, :].uniform_(-epsilon[i][0][0].item(), epsilon[i][0][0].item())
        delta.data = clamp(delta, input_lower_limit - X, input_upper_limit - X)
        delta.requires_grad = True
        for _ in range(attack_iters):
            output = model(X + delta)
            index = torch.where(output.max(1)[1] == y)
            if len(index[0]) == 0:
                break
            loss = F.cross_entropy(output, y)
            loss.backward()
            grad = delta.grad.detach()
            d = delta[index[0], :, :, :]
            g = grad[index[0], :, :, :]
            d = clamp(d + alpha * torch.sign(g), -epsilon, epsilon)
            d = clamp(d, input_lower_limit - X[index[0], :, :, :], input_upper_limit - X[index[0], :, :, :])
            delta.data[index[0], :, :, :] = d
            delta.grad.zero_()
        all_loss = F.cross_entropy(model(X + delta), y, reduction='none').detach()
        max_delta[all_loss >= max_loss] = delta.detach()[all_loss >= max_loss]
        max_loss = torch.max(max_loss, all_loss)
    return max_delta
def evaluate_standard(test_loader, model):
    test_loss = 0
    test_acc = 0
    n = 0
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for i, (X, y) in enumerate(test_loader):
            X, y = X.to(device), y.to(device)
            output = model(X)
            loss = F.cross_entropy(output, y)
            test_loss += loss.item() * y.size(0)
            test_acc += (output.max(1)[1] == y).sum().item()
            n += y.size(0)
    return test_loss / n, test_acc / n
def evaluate_pgd(test_loader, model, attack_iters, restarts, epsilon):
    device = next(model.parameters()).device
    alpha = ((2 / 255.) / std).to(device)
    epsilon = (epsilon / std).to(device)
    pgd_loss = 0
    pgd_acc = 0
    n = 0
    model.eval()
    for i, (X, y) in enumerate(test_loader):
        X, y = X.to(device), y.to(device)
        pgd_delta = attack_pgd(model, X, y, epsilon, alpha, attack_iters, restarts)
        with torch.no_grad():
            output = model(normalize(X + pgd_delta))
            loss = F.cross_entropy(output, y)
            pgd_loss += loss.item() * y.size(0)
            pgd_acc += (output.max(1)[1] == y).sum().item()
            n += y.size(0)
    return pgd_loss / n, pgd_acc / n


def perturb_pgd(net, data, label, steps, eps, restarts=1):
    if restarts < 1:
        raise ValueError("restarts must be at least 1")

    nat = data.detach()
    best_adv = nat.clone()
    best_loss = torch.full((nat.size(0),), float('-inf'), device=nat.device)
    step_size = eps / 10 * 2

    for _ in range(restarts):
        x = nat + (torch.rand_like(nat) - 0.5) * 2 * eps
        x = torch.clamp(x, 0, 1)
        for _ in range(steps):
            x.requires_grad_()
            output = net(x)
            loss = F.cross_entropy(output, label)
            grad = torch.autograd.grad(loss, x)[0]
            x = x.detach() + step_size * torch.sign(grad)
            noise = torch.clamp(x - nat, min=-eps, max=eps)
            x = torch.clamp(nat + noise, 0, 1)

        with torch.no_grad():
            loss = F.cross_entropy(net(x), label, reduction='none')
        update = loss >= best_loss
        best_adv[update] = x.detach()[update]
        best_loss = torch.maximum(best_loss, loss)

    return best_adv.detach()

def perturb_fgsm(net, nat, label, eps):
    nat.requires_grad = True
    x = nat + (torch.rand_like(nat) - 0.5) * 2 * eps
    x = torch.clamp(x, 0, 1)
    step_size = eps
    output = net(x)
    loss = F.cross_entropy(output, label)
    grad = torch.autograd.grad(loss, x)[0]

    x = x + step_size * torch.sign(grad)
    noise = x - nat
    noise = torch.min(noise, torch.ones_like(noise) * eps)
    noise = torch.max(noise, -torch.ones_like(noise) * eps)
    x = nat + noise
    x = torch.clamp(x, 0, 1)
    return x.detach()


def eval_adv_test_whitebox(model, test_loader, args):
    """
    evaluate model by white-box attack
    """
    model.eval()
    robust_err_total = 0
    device = next(model.parameters()).device
    Attack = autoattack.AutoAttack(model, eps=args.epsilon, version='standard', device=device)
    total = 0
    Attack.attacks_to_run = ['apgd-ce', 'apgd-t']
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)

        adv = Attack.run_standard_evaluation(data, target, bs=len(data))

        with torch.no_grad():
            logits = model(adv)
            err_robust = (torch.argmax(logits, dim=1)!=target).sum()
        robust_err_total += err_robust.item()
        total += len(data)
        print(err_robust.item(), total, robust_err_total)

    robust_err_total = robust_err_total/total
    print('Adv. Acc.: ', 1 - robust_err_total)



parser = argparse.ArgumentParser(description='PyTorch CIFAR PGD Attack Evaluation')
parser.add_argument('--batch-size', type=int, default=256, metavar='N', help='input batch size for testing (default: 200)')
parser.add_argument('--epsilon', default=8, type=float, help='perturbation')
parser.add_argument('--checkpoint', default='./results/last.pth', help='checkpoint for white-box attack evaluation')
parser.add_argument('--data-dir', default='./data', help='directory containing the CIFAR datasets')
parser.add_argument('--num-workers', default=2, type=int)
parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='PyTorch device, for example cuda, cuda:0, or cpu')
parser.add_argument('--arch', default='Resnet18',choices=['WideResNet', 'PreActResNet18', 'Resnet18', 'resnet50'], help='Adversarial training method: at or trades')
parser.add_argument('--dataset', default='cifar10')

args = parser.parse_args()
args.epsilon = args.epsilon/255

def main():
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available')
    if args.dataset != 'imagenet':
        train_loader, test_loader, n_ex = data.load_data(
            args.dataset, args.batch_size, args.num_workers, data_dir=args.data_dir
        )
    else:
        test_loader = data.load_data_imagenet_val(
            args.dataset, args.batch_size, args.num_workers, data_dir=args.data_dir
        )

    model = ResNet18().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    model.eval()
    Attack = autoattack.AutoAttack(model, eps=args.epsilon, version='standard', device=device)
    accs, losses = [], []
    pbar = tqdm.tqdm(enumerate(test_loader), total=len(test_loader))
    for i, (X, y) in pbar:
        image, target = X.to(device), y.to(device)
        nat = image.clone()
        adv_autoattack = Attack.run_standard_evaluation(image, target, bs=len(image))
        adv_pgd10 = perturb_pgd(model, image, target, 10, args.epsilon, restarts=1)
        adv_pgd50 = perturb_pgd(model, image, target, 50, args.epsilon, restarts=10)
        adv_fgsm = perturb_fgsm(model, image, target, args.epsilon)
        eval_list = [nat, adv_pgd10, adv_pgd50, adv_fgsm, adv_autoattack]
        tmp_loss = []
        tmp_acc = []
        with torch.no_grad():
            for adv in eval_list:
                logits = model(adv)
                loss = F.cross_entropy(logits, target, reduction='none')
                acc = torch.argmax(logits, dim=1) == target
                tmp_acc.append(acc.cpu().numpy())
                tmp_loss.append(loss.cpu().numpy())
            tmp_acc = np.stack(tmp_acc, axis=0)
            tmp_loss = np.stack(tmp_loss, axis=0)
        accs.append(tmp_acc)
        losses.append(tmp_loss)
        pbar.set_postfix(acc=tmp_acc.mean(axis=1))

    losses = np.concatenate(losses, axis=1)
    accs = np.concatenate(accs, axis=1)

    print('Nat Acc  PGD10 Acc  PGD50 Acc  FGSM Acc  AA Acc')
    output_str = []
    for i in range(len(losses)):
        output_str.append("{:.4f}\t".format(accs[i].mean()))
    print(" ".join(output_str))


if __name__ == '__main__':
    main()

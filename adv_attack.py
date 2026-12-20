import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def get_adv_pgd(model, x_nat, y, step_size, epsilon, num_steps):
    model.eval()
    ce_loss = nn.CrossEntropyLoss()

    x_adv = (torch.rand_like(x_nat) - 0.5) * 2 * epsilon + x_nat
    x_adv = torch.clamp(x_adv, 0, 1)

    for i in range(num_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_kl = ce_loss(model(x_adv), y)
        grad = torch.autograd.grad(loss_kl, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x_nat - epsilon), x_nat + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

    return x_adv

def _label_smoothing(label, factor):
    one_hot = np.eye(10)[label.detach().cpu().numpy()]

    result = one_hot * factor + (one_hot - 1.) * ((factor - 1) / float(10 - 1))

    return result
from torch.autograd import Variable

def label_smoothing_tiny(label, factor):
    one_hot = np.eye(200)[label.detach().cpu().numpy()]

    result = one_hot * factor + (one_hot - 1.) * ((factor - 1) / float(200 - 1))

    return result
from torch.autograd import Variable

def LabelSmoothLoss(input, target):
    log_prob = F.log_softmax(input, dim=-1)
    loss = (-target * log_prob).sum(dim=-1).mean()
    return loss

def get_soft_adv_grad_constant_step_size_adr(model, x_nat, delta, next_delta, momentum_tmp, y, step_size, epsilon):
    model.eval()
    delta.requires_grad_()
    with torch.enable_grad():
        outputs = model(delta + x_nat)
        loss = F.cross_entropy(outputs, y)
    # grad = torch.autograd.grad(loss, [delta])[0]
    decay = 0.3
    loss.backward(retain_graph=True)
    # x_grad = grad.detach()
    x_grad = delta.grad.detach()
    grad_norm = torch.norm(x_grad, p=1)
    momentum_tmp = x_grad / grad_norm + momentum_tmp * decay
    next_delta.data = torch.clamp(delta + step_size * torch.sign(momentum_tmp), -epsilon, epsilon)
    next_delta.data = torch.clamp(next_delta, 0 - x_nat, 1 - x_nat)
    delta.data = torch.clamp(delta.detach() + step_size * torch.sign(x_grad.detach()),-epsilon, epsilon)
    delta.data = torch.clamp(delta, 0 - x_nat, 1 - x_nat)

    return delta, next_delta, momentum_tmp


def get_pgd_multistep(model, x_nat, y, step_size, epsilon, num_steps):
    model.eval()
    delta = torch.zeros_like(x_nat, requires_grad=True)
    for step in range(num_steps):
        if delta.grad is not None:
            delta.grad.zero_()
        outputs = model(x_nat + delta)
        loss = F.cross_entropy(outputs, y)
        loss.backward()
        with torch.no_grad():

            grad_sign = delta.grad.sign()
            delta.data = delta.data + step_size * grad_sign
            delta.data = torch.clamp(delta.data, -epsilon, epsilon)
            delta.data = torch.clamp(delta.data, 0 - x_nat, 1 - x_nat)

    return delta.detach()



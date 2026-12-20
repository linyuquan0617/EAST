from __future__ import print_function

import argparse
import os
from utils import *
import adv_attack
import data
from data_aug import *
from models.resnet import ResNet18
from timm.utils import ModelEmaV2
import tqdm

parser = argparse.ArgumentParser(description='PyTorch EAST Adversarial Training')

parser.add_argument('--batch-size', type=int, default=128, metavar='N',
                    help='input batch size for training (default: 64)')
parser.add_argument('--test-batch-size', type=int, default=128, metavar='N',
                    help='input batch size for testing (default: 64)')
parser.add_argument('--epochs', type=int, default=30, metavar='N', #30
                    help='number of epochs to train')
parser.add_argument('--epochs-reset', type=int, default=10, metavar='N',
                    help='number of epochs to reset perturbation')
parser.add_argument('--weight-decay', '--wd', default=5e-4,
                    type=float, metavar='W')
parser.add_argument('--lr', type=float, default=0.1, metavar='LR',
                    help='learning rate')
parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                    help='SGD momentum')
parser.add_argument('--dataset', default='cifar10')
parser.add_argument('--num-workers', default=4, type=int)
parser.add_argument('--arch', default='ResNet18', choices=['WideResNet', 'PreActResNet18', 'ResNet18', 'ResNet50'],
                    help='Adversarial training method: at or trades')
parser.add_argument('--decay-steps', default=[24, 28], type=int, nargs="+") #24 28
parser.add_argument('--epsilon', default=8, type=int,
                    help='perturbation')
parser.add_argument('--num-steps', default=1, type=int,
                    help='perturb number of steps')
parser.add_argument('--step-size', default=8, type=float,
                    help='perturb step size')
parser.add_argument('--warmup-epochs', type=int, default=5, metavar='N',
                    help='number of epochs to train')
parser.add_argument('--model-dir', default='./results/EAST_cifar10',
                    help='directory of model for saving checkpoint')
parser.add_argument('--data-dir', default='./data/', help='directory containing the CIFAR datasets')
parser.add_argument('--device', default='cuda:2' if torch.cuda.is_available() else 'cpu',
                    help='PyTorch device, for example cuda, cuda:0, or cpu')
parser.add_argument('--seed', default=0, type=int, help='Random seed')

args = parser.parse_args()


epochs_reset = args.epochs_reset
args.epsilon = args.epsilon/255
args.step_size = args.step_size/255
model_dir = args.model_dir
def info_aug(tensor, transform_info):
    x = transform_info['crop']['x']
    y = transform_info['crop']['y']
    flipped = transform_info['flipped']
    batch_size = tensor.shape[0]
    new_tensor = torch.zeros(size=(batch_size, 3, 32, 32), device=tensor.device)

    for i in range(batch_size):
        flip_t = int(flipped[i])
        x_t = int(x[i])
        y_t = int(y[i])
        if flip_t:
            tensor[i] = torch.flip(tensor[i], [2])
        new_tensor[i] = tensor[i, :, x_t:x_t + 32, y_t:y_t + 32]

    return new_tensor

class ADR:
    def __init__(self, num_classes, total_epochs, train_loader_length,
                 temperature_low=2, temperature_high=2.5,  # 2 2.5
                 interpolation_low=0.5, interpolation_high=0.95):  # 0.7 0.95

        self.num_classes = num_classes
        self.temperature_scheduler = self._cosine_scheduler(temperature_high, temperature_low, total_epochs,
                                                            train_loader_length)
        self.interpolation_scheduler = self. _cosine_scheduler(interpolation_low, interpolation_high, total_epochs,
                                                              train_loader_length)
    def _cosine_scheduler(self, base_value, final_value, epochs, niter_per_epoch):
        iters = np.arange(epochs * niter_per_epoch)
        schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))
        return schedule

    def __call__(self, img, label,teacher_model, step):

        with torch.no_grad():
            one_hot_label = F.one_hot(label, num_classes=self.num_classes).float()

            logits_teacher = teacher_model(img) / self.temperature_scheduler[step]
            prob_teacher = F.softmax(logits_teacher, dim=1)

            target_prob = torch.gather(prob_teacher, 1, label.unsqueeze(1)).squeeze()
            max_prob, _ = torch.max(prob_teacher, 1)

            prob_per_img = self.interpolation_scheduler[step] - (max_prob - target_prob)
            prob_per_img = torch.clamp(prob_per_img, min=0.0, max=1.0).unsqueeze(1)

            rectified_label = prob_per_img * prob_teacher + (1 - prob_per_img) * one_hot_label

        return rectified_label


def soft_kendall_tau_corrected(x, y, temperature=1):
    B, C = x.shape
    x_diff = x.unsqueeze(2) - x.unsqueeze(1)
    y_diff = y.unsqueeze(2) - y.unsqueeze(1)
    sign_agreement = torch.tanh((x_diff * y_diff) / temperature)
    mask = torch.triu(torch.ones(C, C, dtype=torch.bool, device=x.device), diagonal=1)
    valid_agreements = sign_agreement[:, mask]
    tau = valid_agreements.mean(dim=1)
    return -tau.mean()

def train(args, model, teacher_model ,train_loader,delta, optimizer, scheduler, momentum, epoch , global_step, adr,  prev_adv_images):
    model.train()
    criterion_ce = nn.CrossEntropyLoss(reduction='none')
    device = next(model.parameters()).device
    pbar = tqdm.tqdm(enumerate(train_loader), total=len(train_loader))
    for batch_idx, (data, label, index) in pbar:
        nat = data.to(device)
        label = label.to(device)
        index = index.to(device)
        with torch.no_grad():
            delta_trans = delta[index]
            next_delta = delta_trans.clone()
            momentum_tmp = momentum[index]
            nat_trans, transform_info = aug(nat)
            adv_trans = torch.clamp(delta_trans + nat_trans, 0, 1)

        if epoch == 0:
            rect_input = nat_trans
        else:
            rect_input = prev_adv_images[index]

        rectified_label = adr(rect_input, label, teacher_model.module, global_step)
        global_step = global_step + 1
        delta_t, next_delta, momentum_tmp = adv_attack.get_soft_adv_grad_constant_step_size_adr(
            model=model,
            x_nat=nat_trans,
            delta=delta_trans,
            next_delta=next_delta,
            momentum_tmp=momentum_tmp,
            y=rectified_label,
            step_size=args.step_size,
            epsilon=args.epsilon
        )

        next_adv_trans = nat_trans + delta_t
        prev_adv_images[index] = next_adv_trans.detach().clone()

        loss_fn = torch.nn.MSELoss(reduce=True, size_average=True)

        model.train()
        optimizer.zero_grad()

        stu_adv_outputs = model(next_adv_trans)
        adv_outputs = model(adv_trans)

        t_adv_outputs = teacher_model.module(next_adv_trans)
        combined_logits = 0.8 * stu_adv_outputs + 0.2 * t_adv_outputs
        softmax_s= F.softmax(stu_adv_outputs, dim=1)
        softmax_t= F.softmax(t_adv_outputs, dim=1)
        loss_correlation = soft_kendall_tau_corrected(softmax_s, softmax_t.detach())

        loss_adv = criterion_ce(combined_logits, rectified_label)
        loss_reg = 2.5 * loss_fn(stu_adv_outputs.float(), adv_outputs.float())
        loss = loss_adv.mean() +  loss_reg.mean() +  loss_correlation

        loss.backward()
        optimizer.step()
        scheduler.step()
        delta[index] = next_delta
        momentum[index] = momentum_tmp

        teacher_model.update(model)


def main():
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available')
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    os.makedirs(model_dir, exist_ok=True)
    model = ResNet18().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    print('load data...')
    train_loader, test_loader, n_ex = data.load_data(
        args.dataset,
        args.batch_size,
        args.num_workers,
        data_dir=args.data_dir,
        test_batch_size=args.test_batch_size,
    )
    delta = (torch.rand([n_ex] + data.shapes_dict[args.dataset], dtype=torch.float32, device=device) * 2 - 1) * args.epsilon
    momentum = torch.zeros([n_ex] + data.shapes_dict[args.dataset], dtype=torch.float32, device=device)
    decay_steps = [x * len(train_loader) for x in args.decay_steps]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=decay_steps, gamma=0.1)
    adr = ADR(num_classes=10, total_epochs=args.epochs, train_loader_length=len(train_loader))

    teacher_model = ModelEmaV2(model, decay=0.995)
    prev_adv_images = torch.zeros_like(delta)
    print('begin training...')
    for epoch in range(0, args.epochs ):
        if epoch % epochs_reset == 0 and epoch != args.epochs and epoch != 0:
            nn.init.uniform_(delta, -args.epsilon, args.epsilon)
        print('Epoch: ', epoch)
        train(args, model,teacher_model, train_loader, delta, optimizer, scheduler, momentum, epoch, epoch * len(train_loader), adr, prev_adv_images)
    torch.save(model.state_dict(), os.path.join(model_dir, 'last_model.pth'))
    print("last had saved")


if __name__ == '__main__':
    main()

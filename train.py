import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
import torch.backends.cudnn as cudnn
from data_loader import ImagerLoader
from args import get_parser
from trijoint import im2recipe
import mlflow
import mlflow.pytorch

parser = get_parser()
opts = parser.parse_args()

if not(torch.cuda.device_count()):
    device = torch.device(*('cpu',0))
else:
    torch.cuda.manual_seed(opts.seed)
    device = torch.device(*('cuda',0))

def main():
    model = im2recipe()
    model.visionMLP = torch.nn.DataParallel(model.visionMLP)
    model.to(device)

    cosine_crit = nn.CosineEmbeddingLoss(0.1).to(device)
    if opts.semantic_reg:
        weights_class = torch.Tensor(opts.numClasses).fill_(1)
        weights_class[0] = 0
        class_crit = nn.CrossEntropyLoss(weight=weights_class).to(device)
        criterion = [cosine_crit, class_crit]
    else:
        criterion = cosine_crit

    vision_params = list(map(id, model.visionMLP.parameters()))
    base_params = filter(lambda p: id(p) not in vision_params, model.parameters())

    optimizer = torch.optim.Adam([
        {'params': base_params},
        {'params': model.visionMLP.parameters(), 'lr': opts.lr*opts.freeVision}
    ], lr=opts.lr*opts.freeRecipe)

    if opts.resume:
        if os.path.isfile(opts.resume):
            print("=> loading checkpoint '{}'".format(opts.resume))
            checkpoint = torch.load(opts.resume)
            opts.start_epoch = checkpoint['epoch']
            best_val = checkpoint['best_val']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint '{}' (epoch {})".format(opts.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(opts.resume))
            best_val = float('inf')
    else:
        best_val = float('inf')

    valtrack = 0

    print('There are %d parameter groups' % len(optimizer.param_groups))
    print('Initial base params lr: %f' % optimizer.param_groups[0]['lr'])
    print('Initial vision params lr: %f' % optimizer.param_groups[1]['lr'])

    # mlflow setup
    try:
        mlflow.end_run()
    except:
        pass

    mlflow.set_experiment("im2recipe")
    mlflow.start_run()

    mlflow.log_params({
        "lr": opts.lr,
        "batch_size": opts.batch_size,
        "embedding_dim": opts.embDim,
        "margin": 0.1,
        "epochs": opts.epochs,
        "workers": opts.workers,
        "semantic_reg": opts.semantic_reg,
        "cos_weight": opts.cos_weight,
        "cls_weight": opts.cls_weight,
        "free_vision": opts.freeVision,
        "medr_N": opts.medr,
    })

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    cudnn.benchmark = True

    train_loader = torch.utils.data.DataLoader(
        ImagerLoader(opts.img_path,
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(256),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]), data_path=opts.data_path, partition='train', sem_reg=opts.semantic_reg),
        batch_size=opts.batch_size, shuffle=True,
        num_workers=opts.workers, pin_memory=True)
    print('Training loader prepared.')

    val_loader = torch.utils.data.DataLoader(
        ImagerLoader(opts.img_path,
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]), data_path=opts.data_path, sem_reg=opts.semantic_reg, partition='val'),
        batch_size=opts.batch_size, shuffle=False,
        num_workers=opts.workers, pin_memory=True)
    print('Validation loader prepared.')

    for epoch in range(opts.start_epoch, opts.epochs):
        epoch_start = time.time()
        train_loss = train(train_loader, model, criterion, optimizer, epoch)

        if (epoch+1) % opts.valfreq == 0 and epoch != 0:
            val_loss, medR, recall = validate(val_loader, model, criterion)
            epoch_time = time.time() - epoch_start

            mlflow.log_metrics({
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "medR": float(medR),
                "recall_at_1": float(recall[1]),
                "recall_at_5": float(recall[5]),
                "recall_at_10": float(recall[10]),
                "epoch_time_sec": float(epoch_time),
                "vision_lr": float(optimizer.param_groups[1]['lr']),
                "recipe_lr": float(optimizer.param_groups[0]['lr']),
            }, step=epoch)

            if val_loss >= best_val:
                valtrack += 1
            else:
                valtrack = 0
            if valtrack >= opts.patience:
                opts.freeVision = opts.freeRecipe; opts.freeRecipe = not(opts.freeVision)
                adjust_learning_rate(optimizer, epoch, opts)
                valtrack = 0

            is_best = val_loss < best_val
            best_val = min(val_loss, best_val)

            if is_best:
                mlflow.pytorch.log_model(model, artifact_path=f"model_epoch_{epoch}")

            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'best_val': best_val,
                'optimizer': optimizer.state_dict(),
                'valtrack': valtrack,
                'freeVision': opts.freeVision,
                'curr_val': val_loss,
            }, is_best)

            print('** Validation: %f (best) - %d (valtrack)' % (best_val, valtrack))

    mlflow.end_run()

def train(train_loader, model, criterion, optimizer, epoch):
    cos_losses = AverageMeter()
    if opts.semantic_reg:
        img_losses = AverageMeter()
        rec_losses = AverageMeter()

    model.train()
    end = time.time()

    for i, (input, target) in enumerate(train_loader):
        input_var = [input[j].to(device) for j in range(len(input))]
        target_var = [target[j].to(device) for j in range(len(target))]

        output = model(input_var[0], input_var[1], input_var[2], input_var[3], input_var[4])

        if opts.semantic_reg:
            cos_loss = criterion[0](output[0], output[1], target_var[0].float())
            img_loss = criterion[1](output[2], target_var[1])
            rec_loss = criterion[1](output[3], target_var[2])
            loss = opts.cos_weight * cos_loss + opts.cls_weight * img_loss + opts.cls_weight * rec_loss
            cos_losses.update(cos_loss.data, input[0].size(0))
            img_losses.update(img_loss.data, input[0].size(0))
            rec_losses.update(rec_loss.data, input[0].size(0))
        else:
            loss = criterion(output[0], output[1], target_var[0])
            cos_losses.update(loss.data[0], input[0].size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        end = time.time()

    if opts.semantic_reg:
        print('Epoch: {0}\tcos loss {cos_loss.val:.4f} ({cos_loss.avg:.4f})\timg Loss {img_loss.val:.4f} ({img_loss.avg:.4f})\trec loss {rec_loss.val:.4f} ({rec_loss.avg:.4f})\tvision ({visionLR}) - recipe ({recipeLR})\t'.format(
            epoch, cos_loss=cos_losses, img_loss=img_losses, rec_loss=rec_losses,
            visionLR=optimizer.param_groups[1]['lr'], recipeLR=optimizer.param_groups[0]['lr']))
    else:
        print('Epoch: {0}\tLoss {loss.val:.4f} ({loss.avg:.4f})\tvision ({visionLR}) - recipe ({recipeLR})\t'.format(
            epoch, loss=cos_losses, visionLR=optimizer.param_groups[1]['lr'],
            recipeLR=optimizer.param_groups[0]['lr']))

    return cos_losses.avg

def validate(val_loader, model, criterion):
    model.eval()
    end = time.time()

    for i, (input, target) in enumerate(val_loader):
        input_var = [input[j].to(device) for j in range(len(input))]
        target_var = [target[j].to(device) for j in range(len(target)-2)]

        output = model(input_var[0], input_var[1], input_var[2], input_var[3], input_var[4])

        if i == 0:
            data0 = output[0].data.cpu().numpy()
            data1 = output[1].data.cpu().numpy()
            data2 = target[-2]
            data3 = target[-1]
        else:
            data0 = np.concatenate((data0, output[0].data.cpu().numpy()), axis=0)
            data1 = np.concatenate((data1, output[1].data.cpu().numpy()), axis=0)
            data2 = np.concatenate((data2, target[-2]), axis=0)
            data3 = np.concatenate((data3, target[-1]), axis=0)

    medR, recall = rank(opts, data0, data1, data2)
    print('* Val medR {medR:.4f}\tRecall {recall}'.format(medR=medR, recall=recall))
    return medR, medR, recall

def rank(opts, img_embeds, rec_embeds, rec_ids):
    random.seed(opts.seed)
    type_embedding = opts.embtype
    im_vecs = img_embeds
    instr_vecs = rec_embeds
    names = rec_ids

    idxs = np.argsort(names)
    names = names[idxs]

    N = opts.medr
    idxs = range(N)
    glob_rank = []
    glob_recall = {1:0.0, 5:0.0, 10:0.0}

    for i in range(10):
        ids = random.sample(range(0, len(names)), N)
        im_sub = im_vecs[ids, :]
        instr_sub = instr_vecs[ids, :]
        ids_sub = names[ids]

        if type_embedding == 'image':
            sims = np.dot(im_sub, instr_sub.T)
        else:
            sims = np.dot(instr_sub, im_sub.T)

        med_rank = []
        recall = {1:0.0, 5:0.0, 10:0.0}

        for ii in idxs:
            name = ids_sub[ii]
            sim = sims[ii, :]
            sorting = np.argsort(sim)[::-1].tolist()
            pos = sorting.index(ii)

            if (pos+1) == 1: recall[1] += 1
            if (pos+1) <= 5: recall[5] += 1
            if (pos+1) <= 10: recall[10] += 1
            med_rank.append(pos+1)

        for i in recall.keys():
            recall[i] = recall[i] / N

        for i in recall.keys():
            glob_recall[i] += recall[i]
        glob_rank.append(np.median(med_rank))

    for i in glob_recall.keys():
        glob_recall[i] = glob_recall[i] / 10

    return np.average(glob_rank), glob_recall

def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    filename = opts.snapshots + 'model_e%03d_v-%.3f.pth.tar' % (state['epoch'], state['best_val'])
    if is_best:
        torch.save(state, filename)

class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def adjust_learning_rate(optimizer, epoch, opts):
    optimizer.param_groups[0]['lr'] = opts.lr * opts.freeRecipe
    optimizer.param_groups[1]['lr'] = opts.lr * opts.freeVision
    print('Initial base params lr: %f' % optimizer.param_groups[0]['lr'])
    print('Initial vision lr: %f' % optimizer.param_groups[1]['lr'])
    opts.patience = 3

if __name__ == '__main__':
    main()

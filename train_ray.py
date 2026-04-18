import os
import sys
import tempfile
import ray
from ray import train
from ray.train import ScalingConfig, RunConfig, FailureConfig
from ray.train.torch import TorchTrainer


def train_func(config):
    import os
    import sys
    import tempfile
    import random
    import numpy as np
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    import torch.backends.cudnn as cudnn
    import mlflow
    import mlflow.pytorch

    # set sys.argv before importing anything that calls parse_args at module level
    sys.argv = [
        'train_ray.py',
        '--img_path', config['img_path'],
        '--data_path', config['data_path'],
        '--ingrW2V', config['ingrW2V'],
        '--snapshots', config['snapshots'],
        '--batch_size', str(config['batch_size']),
        '--lr', str(config['lr']),
        '--epochs', str(config['epochs']),
        '--valfreq', str(config['valfreq']),
        '--workers', str(config['workers']),
    ]

    # now safe to import modules that call parse_args at module level
    from data_loader import ImagerLoader
    from args import get_parser
    from trijoint import im2recipe

    parser = get_parser()
    opts = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.cuda.manual_seed(opts.seed)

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
        {'params': model.visionMLP.parameters(), 'lr': opts.lr * opts.freeVision}
    ], lr=opts.lr * opts.freeRecipe)

    # resume from checkpoint if recovering from failure
    checkpoint = train.get_checkpoint()
    start_epoch = 0
    best_val = float('inf')
    if checkpoint:
        with checkpoint.as_directory() as ckpt_dir:
            ckpt = torch.load(os.path.join(ckpt_dir, 'checkpoint.pth'))
            model.load_state_dict(ckpt['state_dict'])
            optimizer.load_state_dict(ckpt['optimizer'])
            start_epoch = ckpt['epoch']
            best_val = ckpt['best_val']
            print(f"resumed from epoch {start_epoch}")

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

    # mlflow logging only from rank 0 to avoid duplicate runs
    rank = train.get_context().get_world_rank()
    if rank == 0:
        try:
            mlflow.end_run()
        except:
            pass
        mlflow.set_tracking_uri(config['mlflow_uri'])
        mlflow.set_experiment("im2recipe-ray")
        mlflow.start_run(run_name=config.get('run_name', 'ray-run'))
        mlflow.log_params({
            "lr": opts.lr,
            "batch_size": opts.batch_size,
            "epochs": opts.epochs,
            "embedding_dim": opts.embDim,
            "semantic_reg": opts.semantic_reg,
            "framework": "Ray Train + PyTorch",
        })

    for epoch in range(start_epoch, opts.epochs):
        model.train()
        cos_losses = []

        for i, (input, target) in enumerate(train_loader):
            input_var = [input[j].to(device) for j in range(len(input))]
            target_var = [target[j].to(device) for j in range(len(target))]
            output = model(input_var[0], input_var[1], input_var[2], input_var[3], input_var[4])

            if opts.semantic_reg:
                cos_loss = criterion[0](output[0], output[1], target_var[0].float())
                img_loss = criterion[1](output[2], target_var[1])
                rec_loss = criterion[1](output[3], target_var[2])
                loss = opts.cos_weight * cos_loss + opts.cls_weight * img_loss + opts.cls_weight * rec_loss
                cos_losses.append(cos_loss.item())
            else:
                loss = criterion(output[0], output[1], target_var[0])
                cos_losses.append(loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        avg_loss = sum(cos_losses) / len(cos_losses)
        print(f"Epoch {epoch} loss: {avg_loss:.4f}")

        # save checkpoint every epoch - this is the core fault tolerance mechanism
        with tempfile.TemporaryDirectory() as tmpdir:
            torch.save({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_val': best_val,
            }, os.path.join(tmpdir, 'checkpoint.pth'))
            train.report(
                {"train_loss": avg_loss, "epoch": epoch},
                checkpoint=train.Checkpoint.from_directory(tmpdir)
            )

        if (epoch + 1) % opts.valfreq == 0 and epoch != 0:
            model.eval()
            all_img, all_rec, all_ids = [], [], []

            for i, (input, target) in enumerate(val_loader):
                input_var = [input[j].to(device) for j in range(len(input))]
                output = model(input_var[0], input_var[1], input_var[2], input_var[3], input_var[4])
                all_img.append(output[0].data.cpu().numpy())
                all_rec.append(output[1].data.cpu().numpy())
                all_ids.append(target[-2])

            all_img = np.concatenate(all_img)
            all_rec = np.concatenate(all_rec)

            sims = np.dot(all_img[:1000], all_rec[:1000].T)
            med_ranks = []
            for ii in range(min(1000, len(all_img))):
                pos = np.argsort(sims[ii])[::-1].tolist().index(ii)
                med_ranks.append(pos + 1)
            medR = float(np.median(med_ranks))

            if rank == 0:
                mlflow.log_metrics({"medR": medR, "train_loss": avg_loss}, step=epoch)

            print(f"Val medR: {medR:.1f}")

    if rank == 0:
        mlflow.end_run()


if __name__ == "__main__":
    config = {
        "img_path": "/data/images/",
        "data_path": "/data/",
        "ingrW2V": "/data/text/vocab.bin",
        "snapshots": "/snapshots/ray/",
        "batch_size": 64,
        "lr": 0.001,
        "epochs": 30,
        "valfreq": 5,
        "workers": 4,
        "mlflow_uri": "http://129.114.108.202:8000/",
        "run_name": "ray-fault-tolerant-run",
    }

    ray.init()

    trainer = TorchTrainer(
        train_func,
        train_loop_config=config,
        scaling_config=ScalingConfig(
            num_workers=1,
            use_gpu=True,
            resources_per_worker={"GPU": 1, "CPU": 4}
        ),
        run_config=RunConfig(
            storage_path="/home/cc/ray_results",
            failure_config=FailureConfig(max_failures=2),
        )
    )

    result = trainer.fit()
    print(f"Training result: {result}")

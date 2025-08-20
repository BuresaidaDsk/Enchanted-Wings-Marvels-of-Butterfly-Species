import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import f1_score
from tqdm import tqdm

from .config import Config
from .dataset import make_dataloaders
from .model import build_model
from .utils import set_seed, save_checkpoint, accuracy

def train():
    cfg = Config().ensure()
    set_seed(cfg.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, val_loader, test_loader, class_names = make_dataloaders(
        cfg.train_dir, cfg.val_dir, cfg.test_dir, cfg.image_size, cfg.batch_size, cfg.num_workers, (cfg.mixup_alpha, cfg.cutmix_alpha)
    )

    model = build_model(num_classes=len(class_names), dropout=cfg.dropout, pretrained=cfg.pretrained).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=cfg.cosine_t0)

    scaler = GradScaler(enabled=cfg.amp)

    best_val_f1 = 0.0
    patience = cfg.early_stop_patience
    waited = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss, train_acc = 0.0, 0.0
        for images, targets in tqdm(train_loader, desc=f'Epoch {epoch}/{cfg.epochs} [train]'):
            images, targets = images.to(device), targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=cfg.amp):
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            train_acc  += accuracy(outputs, targets) * images.size(0)

        train_loss /= len(train_loader.dataset)
        train_acc  /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss, val_acc = 0.0, 0.0
        all_preds, all_tgts = [], []
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc=f'Epoch {epoch}/{cfg.epochs} [valid]'):
                images, targets = images.to(device), targets.to(device)
                with autocast(enabled=cfg.amp):
                    outputs = model(images)
                    loss = criterion(outputs, targets)
                val_loss += loss.item() * images.size(0)
                val_acc  += accuracy(outputs, targets) * images.size(0)
                all_preds.extend(outputs.argmax(1).cpu().tolist())
                all_tgts.extend(targets.cpu().tolist())

        from sklearn.metrics import f1_score
        val_loss /= len(val_loader.dataset)
        val_acc  /= len(val_loader.dataset)
        val_f1 = f1_score(all_tgts, all_preds, average='macro')

        scheduler.step(epoch)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f} acc={train_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f}")

        # Checkpointing
        ckpt_path = cfg.out_dir / 'checkpoints' / f'epoch_{epoch:03d}.ckpt'
        save_checkpoint({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'val_f1': val_f1,
            'class_names': class_names,
            'config': cfg.__dict__,
        }, ckpt_path, is_best=val_f1 > best_val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            waited = 0
        else:
            waited += 1
            if waited >= patience:
                print('Early stopping triggered.')
                break

    print(f"Best val macro-F1: {best_val_f1:.4f}")

if __name__ == '__main__':
    train()

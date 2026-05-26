"""MAE自监督预训练: 用全部未标注胸部X线图像学习"正常解剖".
将ViT-B/16 MAE在海量CXR上预训练, backbone获得正常解剖先验后,
接入YOLO11L检测头微调anomaly任务, 对未知病灶更敏感.

数据源:
  - E:\\biyesheji\\datasets\\text_classification_yolo (约60万张)
  - Z:\\datasets (VinBigData/RSNA/ChestX-ray14/BIMCV 约40万张)
  → 总计约100万张CXR, 无需任何标注

参考: He et al. "Masked Autoencoders Are Scalable Vision Learners" (CVPR 2022)
"""
import os, sys, time, random, math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import cv2

PROJECT_ROOT = Path(r"E:\biyesheji")
MAE_OUTPUT = PROJECT_ROOT / "runs/mae/mae_vit_base_cxr_1M_20260526"
MAE_OUTPUT.mkdir(parents=True, exist_ok=True)

# ===== 超参数 =====
IMG_SIZE = 224
PATCH_SIZE = 16
MASK_RATIO = 0.75
BATCH_SIZE = 128
EPOCHS = 200
WARMUP = 10
LR = 1.5e-4
WEIGHT_DECAY = 0.05
DEVICE = "cuda:1"
NUM_WORKERS = 8


class CXRUnlabeledDataset(Dataset):
    """收集所有可用的未标注CXR图像(无论来源/标签)."""
    def __init__(self):
        self.images = []
        sources = [
            (PROJECT_ROOT / "datasets/text_classification_yolo", True),
        ]
        if Path(r"Z:\datasets").exists():
            sources.append((Path(r"Z:\datasets"), True))

        for base_dir, recurse in sources:
            for ext in ["*.jpg", "*.png", "*.jpeg"]:
                pattern = f"**/{ext}" if recurse else ext
                found = list(base_dir.glob(pattern))
                self.images.extend([str(f) for f in found])
                if len(self.images) > 0:
                    break

        random.shuffle(self.images)
        print(f"MAE数据集: {len(self.images):,} 张CXR")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        for _ in range(3):
            try:
                img = cv2.imread(self.images[idx])
                if img is None:
                    idx = random.randint(0, len(self) - 1)
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img.astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                img = (img - mean) / std
                return torch.from_numpy(img).permute(2, 0, 1)
            except Exception:
                idx = random.randint(0, len(self) - 1)
        return torch.zeros(3, IMG_SIZE, IMG_SIZE)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_c=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MaskedAutoencoderViT(nn.Module):
    """ViT-B/16 MAE: encoder + decoder, mask 75% patches."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 embed_dim=768, depth=12, num_heads=12,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4.0):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=0.0, activation="gelu", batch_first=True,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=decoder_embed_dim, nhead=decoder_num_heads,
                dim_feedforward=decoder_embed_dim * 4,
                dropout=0.0, activation="gelu", batch_first=True,
            )
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans)

        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = nn.init.trunc_normal_(self.pos_embed, std=0.02)
        decoder_pos_embed = nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def random_masking(self, x, mask_ratio):
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore

    def forward_encoder(self, x, mask_ratio):
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]
        x, mask, ids_restore = self.random_masking(x, mask_ratio)
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1)
        x = x + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        x = x[:, 1:, :]
        return x

    def forward_loss(self, imgs, pred, mask):
        target = self.patchify(imgs)
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        return loss

    def patchify(self, imgs):
        p = self.patch_embed.patch_size
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        x = x.reshape(imgs.shape[0], h * w, p ** 2 * 3)
        return x

    def forward(self, imgs, mask_ratio=MASK_RATIO):
        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask


def train_mae():
    print("=" * 60)
    print("MAE自监督预训练 - 胸部X线正常解剖学习")
    print(f"数据: 全部未标注CXR")
    print(f"输出: {MAE_OUTPUT}")
    print(f"设备: {DEVICE}, batch={BATCH_SIZE}, epochs={EPOCHS}")
    print("=" * 60)

    dataset = CXRUnlabeledDataset()
    if len(dataset) == 0:
        print("ERROR: 未找到任何CXR图像!")
        return

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    model = MaskedAutoencoderViT().to(DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
    scaler = GradScaler()
    steps_per_epoch = len(loader)

    def lr_schedule(step):
        if step < WARMUP * steps_per_epoch:
            return step / (WARMUP * steps_per_epoch)
        progress = (step - WARMUP * steps_per_epoch) / ((EPOCHS - WARMUP) * steps_per_epoch)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    global_step = 0
    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        epoch_loss = 0.0
        t0 = time.time()

        for imgs in loader:
            lr_scale = lr_schedule(global_step)
            for param_group in optimizer.param_groups:
                param_group["lr"] = LR * lr_scale

            imgs = imgs.to(DEVICE)
            with autocast():
                loss, _, _ = model(imgs, MASK_RATIO)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            global_step += 1

        avg_loss = epoch_loss / steps_per_epoch
        elapsed = time.time() - t0

        print(f"Epoch {epoch:3d}/{EPOCHS} | loss={avg_loss:.6f} | {elapsed:.0f}s | lr={optimizer.param_groups[0]['lr']:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "loss": avg_loss,
            }, MAE_OUTPUT / "best.pt")
            print(f"  -> 保存 best.pt")

        if epoch % 20 == 0:
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "loss": avg_loss,
            }, MAE_OUTPUT / f"checkpoint_epoch{epoch}.pt")

    torch.save(model.state_dict(), MAE_OUTPUT / "final.pt")
    print(f"\nMAE预训练完成! {MAE_OUTPUT}")
    print(f"  encoder权重: {MAE_OUTPUT / 'best.pt'}")
    print(f"  可用于初始化YOLO11L backbone (需权重映射)")


if __name__ == "__main__":
    train_mae()

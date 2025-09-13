# minimal_lane_seg.py  (high-level outline; adapt for your project)
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
import cv2, numpy as np, os

# 1) Dataset (simple)
class LaneDataset(Dataset):
    def __init__(self, img_paths, mask_paths, transform=None):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.transform = transform
    def __len__(self): return len(self.img_paths)
    def __getitem__(self, idx):
        img = cv2.imread(self.img_paths[idx])[:,:,::-1]  # BGR->RGB
        mask = cv2.imread(self.mask_paths[idx], 0)      # grayscale mask (0/255)
        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug['image'], aug['mask']
        img = transforms.ToTensor()(img).float()
        img = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])(img)
        mask = torch.from_numpy((mask>127).astype('float32')).unsqueeze(0)
        return img, mask

# 2) Simple encoder-decoder (ResNet34 encoder + simple decoder)
class SimpleSeg(nn.Module):
    def __init__(self, n_classes=1):
        super().__init__()
        res = models.resnet34(pretrained=True)
        self.enc1 = nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool)  # /4
        self.enc2 = res.layer1  # /4
        self.enc3 = res.layer2  # /8
        self.enc4 = res.layer3  # /16
        self.enc5 = res.layer4  # /32
        # decoder
        self.up4 = nn.ConvTranspose2d(512,256,2,2)
        self.up3 = nn.ConvTranspose2d(256,128,2,2)
        self.up2 = nn.ConvTranspose2d(128,64,2,2)
        self.up1 = nn.ConvTranspose2d(64,64,2,2)
        self.out = nn.Conv2d(64, n_classes, 1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        up_e5 = self.up4(e5)
        if up_e5.shape[-2:] != e4.shape[-2:]:
            up_e5 = torch.nn.functional.interpolate(up_e5, size=e4.shape[-2:], mode='bilinear', align_corners=False)
        d4 = self.relu(up_e5 + e4)
        up_d4 = self.up3(d4)
        if up_d4.shape[-2:] != e3.shape[-2:]:
            up_d4 = torch.nn.functional.interpolate(up_d4, size=e3.shape[-2:], mode='bilinear', align_corners=False)
        d3 = self.relu(up_d4 + e3)
        up_d3 = self.up2(d3)
        if up_d3.shape[-2:] != e2.shape[-2:]:
            up_d3 = torch.nn.functional.interpolate(up_d3, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        d2 = self.relu(up_d3 + e2)
        up_d2 = self.up1(d2)
        if up_d2.shape[-2:] != e1.shape[-2:]:
            up_d2 = torch.nn.functional.interpolate(up_d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
        d1 = self.relu(up_d2 + e1)
        out = self.out(d1)
        return out  # logits

# 3) Loss and training loop
def dice_loss(pred, target, eps=1e-6):
    p = torch.sigmoid(pred)
    inter = (p * target).sum()
    return 1 - (2*inter + eps) / (p.sum() + target.sum() + eps)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SimpleSeg().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
bce = nn.BCEWithLogitsLoss()

# Example single training epoch
def train_epoch(dl):
    model.train()
    running = 0.0
    for imgs, masks in dl:
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        loss = bce(logits, masks) + 0.5 * dice_loss(logits, masks)
        opt.zero_grad(); loss.backward(); opt.step()
        running += loss.item()
    return running / len(dl)

def mask_to_lanes(mask, min_pixels=200):
    # mask: HxW binary numpy array
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), connectivity=8)
    lanes = []
    for lab in range(1, num_labels):
        comp = (labels == lab)
        if comp.sum() < min_pixels: continue
        ys, xs = np.where(comp)
        # fit x = a*y^2 + b*y + c
        coeffs = np.polyfit(ys, xs, 2)
        lanes.append(coeffs)
    return lanes  # list of polynomial coeffs

# Updated mask loader: parses .lines.txt and draws lanes
def load_mask_from_txt(txt_path, shape=(720,1280)):
    mask = np.zeros(shape, dtype='uint8')
    try:
        with open(txt_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                vals = list(map(float, line.split()))
                # Each lane: [x1 y1 x2 y2 ...]
                if len(vals) < 4: continue
                pts = np.array(vals).reshape(-1, 2)
                pts = np.round(pts).astype(int)
                # Swap x/y to (col,row) for cv2
                pts = np.flip(pts, axis=1)
                cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=5)
    except Exception as e:
        pass  # If file is empty or error, return blank mask
    return mask


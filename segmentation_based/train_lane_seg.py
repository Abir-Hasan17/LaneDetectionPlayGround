import os, glob
import torch
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
from torchvision import transforms
from minimal_lane_seg import SimpleSeg, train_epoch, dice_loss

# Mask loader from .lines.txt
def load_mask_from_txt(txt_path, shape=(720,1280)):
    mask = np.zeros(shape, dtype='uint8')
    try:
        with open(txt_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                vals = list(map(float, line.split()))
                if len(vals) < 4: continue
                pts = np.array(vals).reshape(-1, 2)
                pts = np.round(pts).astype(int)
                pts = np.flip(pts, axis=1)
                cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=5)
    except Exception:
        pass
    return mask

class LaneDatasetTxt(Dataset):
    def __init__(self, img_paths, mask_paths, transform=None):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.transform = transform
    def __len__(self):
        l = len(self.img_paths)
        print(f"[DEBUG] LaneDatasetTxt.__len__ = {l}")
        return l
    def __getitem__(self, idx):
        print(f"[DEBUG] LaneDatasetTxt.__getitem__ idx={idx}")
        img = cv2.imread(self.img_paths[idx])[:,:,::-1].copy()  # Fix negative stride
        mask = load_mask_from_txt(self.mask_paths[idx])
        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug['image'], aug['mask']
        img = transforms.ToTensor()(img).float()
        img = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])(img)
        mask = torch.from_numpy((mask>127).astype('float32')).unsqueeze(0)
        return img, mask

if __name__ == "__main__":
    # Collect image and mask paths
    data_root = "d:/University Project/LaneDetectionPlayground/Data/driver_37_30frame"
    all_folders = sorted([f for f in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, f))])
    train_folders = all_folders[:15]
    img_paths = []
    mask_paths = []
    for subdir in train_folders:
        subpath = os.path.join(data_root, subdir)
        imgs = sorted(glob.glob(os.path.join(subpath, "*.jpg")))
        masks = []
        for img in imgs:
            mask_candidate = img.replace('.jpg', '.lines.txt')
            if os.path.exists(mask_candidate):
                masks.append(mask_candidate)
            else:
                masks.append(None)
        img_paths.extend(imgs)
        mask_paths.extend(masks)
    img_paths, mask_paths = zip(*[(i, m) for i, m in zip(img_paths, mask_paths) if m is not None])

    # Dataset and DataLoader
    print(f"[DEBUG] Number of images: {len(img_paths)}")
    print(f"[DEBUG] Number of masks: {len(mask_paths)}")
    dataset = LaneDatasetTxt(img_paths, mask_paths)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    # Model, optimizer, device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SimpleSeg().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bce = torch.nn.BCEWithLogitsLoss()

    # Training loop
    for epoch in range(2):
        print(f"[DEBUG] Starting epoch {epoch+1}")
        model.train()
        running = 0.0
        for batch_idx, (imgs, masks) in enumerate(dataloader):
            print(f"[DEBUG] Epoch {epoch+1} Batch {batch_idx+1}/{len(dataloader)}")
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            # Upsample logits to mask size if needed
            if logits.shape[-2:] != masks.shape[-2:]:
                logits = torch.nn.functional.interpolate(logits, size=masks.shape[-2:], mode='bilinear', align_corners=False)
            loss = bce(logits, masks) + 0.5 * dice_loss(logits, masks)
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item()
            print(f"[DEBUG] Batch {batch_idx+1} Loss: {loss.item():.4f}")
        print(f"Epoch {epoch+1} - Loss: {running/len(dataloader):.4f}")

    # Save trained model
    torch.save(model.state_dict(), "lane_seg_model.pt")
    print("Model saved to lane_seg_model.pt")

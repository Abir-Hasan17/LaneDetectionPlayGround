import os, glob
import torch
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
from torchvision import transforms
from minimal_lane_seg import SimpleSeg
import matplotlib.pyplot as plt

# Mask loader from .lines.txt (same as training)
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
    def __len__(self): return len(self.img_paths)
    def __getitem__(self, idx):
        img = cv2.imread(self.img_paths[idx])[:,:,::-1].copy()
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
    test_folders = all_folders[15:20]
    img_paths = []
    mask_paths = []
    for subdir in test_folders:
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
    dataset = LaneDatasetTxt(img_paths, mask_paths)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    # Model, device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SimpleSeg().to(device)
    # Load trained weights if available
    if os.path.exists('lane_seg_model.pt'):
        model.load_state_dict(torch.load('lane_seg_model.pt', map_location=device))
        print("Loaded trained model weights.")
    else:
        print("No trained model weights found. Using randomly initialized model.")
    model.eval()

    # Visualize predictions
    for idx, (img, mask) in enumerate(dataloader):
        img, mask = img.to(device), mask.to(device)
        with torch.no_grad():
            logits = model(img)
            if logits.shape[-2:] != mask.shape[-2:]:
                logits = torch.nn.functional.interpolate(logits, size=mask.shape[-2:], mode='bilinear', align_corners=False)
            pred = torch.sigmoid(logits)[0,0].cpu().numpy()
        img_np = img[0].cpu().numpy().transpose(1,2,0)
        img_np = (img_np * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406]))
        img_np = np.clip(img_np, 0, 1)
        mask_np = mask[0,0].cpu().numpy()
        # Resize mask and prediction to match image size
        if mask_np.shape != img_np.shape[:2]:
            mask_np = cv2.resize(mask_np, (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_NEAREST)
        if pred.shape != img_np.shape[:2]:
            pred = cv2.resize(pred, (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_NEAREST)
        # Overlay ground truth mask (red) and predicted mask (green) on input image
        overlay_gt = img_np.copy()
        overlay_pred = img_np.copy()
        # Ground truth overlay (red)
        overlay_gt[mask_np > 0.5, 0] = 1.0  # R
        overlay_gt[mask_np > 0.5, 1:] *= 0.5  # dim G,B
        # Predicted overlay (green)
        mask_pred = pred > 0.5
        overlay_pred[mask_pred, 1] = 1.0  # G
        overlay_pred[mask_pred, 0] *= 0.5  # dim R
        overlay_pred[mask_pred, 2] *= 0.5  # dim B
        plt.figure(figsize=(20,8))
        plt.subplot(2,3,1); plt.title('Input Image'); plt.imshow(img_np)
        plt.subplot(2,3,2); plt.title('Ground Truth Mask'); plt.imshow(mask_np, cmap='gray')
        plt.subplot(2,3,3); plt.title('Predicted Mask'); plt.imshow(pred, cmap='gray')
        plt.subplot(2,3,4); plt.title('GT Mask Overlay'); plt.imshow(overlay_gt)
        plt.subplot(2,3,5); plt.title('Pred Mask Overlay'); plt.imshow(overlay_pred)
        plt.tight_layout()
        plt.show()
        if idx >= 9:
            break  # Show only first 10 samples

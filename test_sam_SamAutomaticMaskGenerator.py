import cv2
import numpy as np
import torch
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator

model_type = "vit_t"
sam_checkpoint = "./weights/mobile_sam.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"

mobile_sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
mobile_sam.to(device=device)
mobile_sam.eval()

mask_generator = SamAutomaticMaskGenerator(mobile_sam)
print("模型加载完成")

image = cv2.cvtColor(cv2.imdecode(np.fromfile(r"C:\Users\xin\Desktop\p\uestc\IMG_8383.JPG", dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
print("图片已加载")

masks = mask_generator.generate(image)
print("共分割出", len(masks), "个区域")

result = image.copy()
rng = np.random.default_rng(0)
rng.shuffle(masks)
for m in masks:
    color = rng.integers(0, 255, 3)
    result[m["segmentation"]] = result[m["segmentation"]] * 0.5 + color * 0.5
result = result.astype(np.uint8)

cv2.imwrite("auto_masks.png", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
print("已生成 auto_masks.png")

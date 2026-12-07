import cv2
import numpy as np
import torch
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor

model_type = "vit_t"
sam_checkpoint = "./weights/mobile_sam.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"

mobile_sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
mobile_sam.to(device=device)
mobile_sam.eval()

predictor = SamPredictor(mobile_sam)

image=cv2.cvtColor(cv2.imread(r"C:\Users\xin\Desktop\p\uestc\IMG_8383.JPG"), cv2.COLOR_BGR2RGB)
predictor.set_image(image)
masks, scores, _ = predictor.predict(point_coords=np.array([[500, 1300], [1900, 1200], [700, 300]]), point_labels=np.array([1]))

best = masks[np.argmax(scores)]

cv2.imwrite("mask.png", best.astype(np.uint8) * 255)

result = image.copy()
result[~best] = 0
cv2.imwrite("result.png", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

print("已生成 mask.png 和 result.png")



import torch
import cv2
import numpy as np

# Simple Grad-CAM for EfficientNet-B3 last conv features
class GradCAM:
    def __init__(self, model, target_layer_name='features.8.2.add'):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None

        layer = self._get_layer(target_layer_name)
        layer.register_forward_hook(self._forward_hook)
        layer.register_full_backward_hook(self._backward_hook)

    def _get_layer(self, name):
        module = self.model
        for attr in name.split('.'):
            module = getattr(module, attr)
        return module

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x, class_idx=None):
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        score = logits[:, class_idx]
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=True)

        weights = self.gradients.mean(dim=(2,3), keepdim=True)  # GAP over H,W
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() + 1e-6 - cam.min())
        return cam

def overlay_cam(img_rgb, cam, alpha=0.5):
    heatmap = (cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)[:,:,::-1]) / 255.0
    overlay = (1-alpha) * (img_rgb/255.0) + alpha * heatmap
    overlay = (overlay * 255).astype(np.uint8)
    return overlay

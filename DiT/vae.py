"""Convert packed image latents into a PIL image."""
import torch


def unpack_latents(latents, grid_h, grid_w, patch=2):
    """Reverse Ideogram's packed-channel latent layout (B, L, 128)."""
    b, l, c = latents.shape
    if l != grid_h * grid_w or c % (patch * patch):
        raise ValueError(f"Unexpected packed latent shape: {latents.shape}")
    channels = c // (patch * patch)
    return (latents.reshape(b, grid_h, grid_w, patch, patch, channels)
            .permute(0, 5, 1, 3, 2, 4).contiguous()
            .reshape(b, channels, grid_h * patch, grid_w * patch))


@torch.inference_mode()
def decode_image(vae, latents, grid_h, grid_w):
    from diffusers.image_processor import VaeImageProcessor
    # The Flux2 VAE stores normalization statistics in packed-channel space.
    mean = vae.bn.running_mean.float().view(1, 1, -1).to(latents.device)
    var = vae.bn.running_var.float().view(1, 1, -1).to(latents.device)
    z = latents.float() * torch.sqrt(var + vae.config.batch_norm_eps) + mean
    z = unpack_latents(z, grid_h, grid_w)
    decoded = vae.decode(z.to(vae.dtype), return_dict=False)[0]
    return VaeImageProcessor().postprocess(decoded.float(), output_type="pil")[0]

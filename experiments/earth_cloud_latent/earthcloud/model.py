"""Local spatial bottlenecks; every input reaches the output through a latent."""
import torch
from torch import nn
import torch.nn.functional as F


def latent_support(mask):
    """Exact all-valid support for three 3x3 stride-2, padding-1 layers."""
    if mask.shape[1] != 1:
        mask = mask.all(1, keepdim=True)
    x = mask.float()
    for _ in range(3):
        x = (F.avg_pool2d(x, 3, stride=2, padding=1, count_include_pad=True) >= 1-1e-7).float()
    return x.bool()


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4, 32, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(64, 64, 3, 2, 1), nn.SiLU())

    def forward(self, x, valid):
        return self.net(torch.cat([torch.where(valid, x, 0), valid.to(x.dtype)], dim=1))


class Decoder(nn.Module):
    def __init__(self, latent_channels):
        super().__init__()
        self.net = nn.Sequential(nn.ConvTranspose2d(latent_channels+6, 64, 4, 2, 1), nn.SiLU(),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
                                 nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.SiLU(),
                                 nn.Conv2d(16, 2, 3, 1, 1))

    def forward(self, latent, condition, size):
        if condition.ndim == 2:
            condition = condition[:, :, None, None].expand(-1, -1, *latent.shape[-2:])
        elif condition.ndim == 4:
            condition = F.interpolate(condition, size=latent.shape[-2:], mode='bilinear', align_corners=False)
        else:
            raise ValueError('Conditions must have shape Bx6 or Bx6xHxW')
        y = self.net(torch.cat([latent, condition.to(latent.dtype)], 1))
        return y[:, :, :size[0], :size[1]]


class Autoencoder(nn.Module):
    kind = 'autoencoder'

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder(64)

    def forward(self, x, valid, condition):
        z = self.encoder(x, valid)
        return {'reconstruction': self.decoder(z, condition, x.shape[-2:]), 'earth': z}


class SplitAutoencoder(nn.Module):
    kind = 'split'

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.earth_head = nn.Conv2d(64, 64, 1)
        self.cloud_head = nn.Conv2d(64, 64, 1)
        self.decoder = Decoder(128)

    @classmethod
    def from_teacher(cls, teacher):
        obj = cls()
        obj.encoder.load_state_dict(teacher.encoder.state_dict())
        with torch.no_grad():
            obj.earth_head.weight.copy_(torch.eye(64).reshape(64, 64, 1, 1))
            obj.earth_head.bias.zero_()
            nn.init.normal_(obj.cloud_head.weight, std=.015)
            obj.cloud_head.bias.zero_()
            old = teacher.decoder.state_dict()
            state = obj.decoder.state_dict()
            for name, tensor in old.items():
                if name == 'net.0.weight':
                    state[name][:64].copy_(tensor[:64])
                    state[name][128:].copy_(tensor[64:])
                    nn.init.normal_(state[name][64:128], std=.002)
                else:
                    state[name].copy_(tensor)
            obj.decoder.load_state_dict(state)
        return obj

    def decode(self, earth, cloud, condition, size):
        return self.decoder(torch.cat([earth, cloud], 1), condition, size)

    def forward(self, x, valid, condition, background=False):
        z = self.encoder(x, valid)
        earth, cloud = self.earth_head(z), self.cloud_head(z)
        result = {'earth': earth, 'cloud': cloud, 'reconstruction': self.decode(earth, cloud, condition, x.shape[-2:])}
        if background:
            result['background'] = self.decode(earth, torch.zeros_like(cloud), condition, x.shape[-2:])
        return result

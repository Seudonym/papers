# %%
# Imports
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device {device}")

# %%
# Dataset
if not os.path.exists("tiny_nerf_data.npz"):
    os.system(
        "wget http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/tiny_nerf_data.npz"
    )


# %%
def positional_encoding(x: torch.Tensor, L: int = 4):
    fns = [torch.sin, torch.cos]
    encodings = []
    for i in range(L):
        for fn in fns:
            encodings.append(fn(2**i * x))
    return torch.cat(encodings, dim=-1)


def get_rays(H: int, W: int, focal_length: float, c2w: torch.Tensor):
    device = c2w.device
    i, j = torch.meshgrid(
        torch.arange(W, dtype=torch.float32),
        torch.arange(H, dtype=torch.float32),
        indexing="xy",
    )
    i = i.to(device)
    j = j.to(device)
    ones = torch.ones_like(i, device=device)

    camera_directions = torch.stack(
        [(i - 0.5 * W) / focal_length, -(j - 0.5 * H) / focal_length, -ones], dim=-1
    )

    # c2w is 4x4 and camera_directions are ray directions in camera space
    # world space directions = c2w @ camera space directions
    # c2w[:3, :3] is the rotation matrix
    world_directions = c2w[:3, :3] @ camera_directions.view(H, W, 3, 1)
    ray_directions = world_directions.view(-1, 3)

    # c2w[:3, 3] is the translation matrix, so world space ray origin is just camera position which is
    # just camera space camera position, which is (0,0,0) + translation
    ray_origins = c2w[:3, 3].expand(ray_directions.shape)

    return ray_origins, ray_directions


def render_rays(
    model: nn.Module,
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    near: float,
    far: float,
    num_samples: int,
):
    def batchify(model, chunk):
        return lambda inputs: torch.cat(
            [model(inputs[i : i + chunk]) for i in range(0, inputs.shape[0], chunk)], 0
        )

    device = ray_origins.device
    z_values = torch.linspace(near, far, num_samples, device=device)

    points = (
        ray_origins[..., None, :]
        + ray_directions[..., None, :] * z_values[..., :, None]
    )

    view_directions = ray_directions / torch.norm(ray_directions, dim=-1, keepdim=True)
    view_directions = view_directions[..., None, :].expand(points.shape)

    inputs = torch.cat([points, view_directions], dim=-1)
    raw = batchify(model, 64)(inputs)

    sigma_a = raw[..., 0]  # shape: [batch_size, n_samples]
    rgb = raw[..., 1:]  # shape: [batch_size, n_samples, 3]

    deltas = z_values[..., 1:] - z_values[..., :-1]
    deltas = torch.cat([deltas, torch.tensor([1e10], device=device)], dim=-1)

    alphas = 1.0 - torch.exp(-sigma_a * deltas)  # shape: [batch_size, n_samples]

    ones_shape = (alphas.shape[0], 1)  # shape: [batch_size, 1]

    T = torch.cumprod(
        torch.cat([torch.ones(ones_shape, device=device), 1.0 - alphas + 1e-10], dim=1),
        dim=1,
    )[:, :-1]  # shape: [batch_size, n_samples]

    weights = alphas * T  # shape: [batch_size, n_samples]

    rgb_map = torch.sum(weights.unsqueeze(-1) * rgb, dim=1)  # shape: [batch_size, 3]
    depth_map = torch.sum(weights * z_values, dim=1)  # shape: [batch_size]
    acc_map = torch.sum(weights, dim=-1)  # shape: [batch_size]

    return rgb_map, depth_map, acc_map


# %%
class NeRF(nn.Module):
    def __init__(
        self,
    ) -> None:
        super().__init__()
        self.encoded_position_dim = 60
        self.encoded_view_dim = 24
        self.hidden_dim = 256

        self.input_block = nn.Sequential(
            nn.Linear(self.encoded_position_dim, self.hidden_dim), nn.ReLU()
        )

        self.preskip_block = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )

        self.skip_block = nn.Sequential(
            nn.Linear(self.hidden_dim + self.encoded_position_dim, self.hidden_dim),
            nn.ReLU(),
        )

        self.postskip_block = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )

        self.density_block = nn.Sequential(
            nn.Linear(self.hidden_dim, 1),
            nn.ReLU(),
        )

        self.prefinal_linear = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.color_block = nn.Sequential(
            nn.Linear(self.hidden_dim + self.encoded_view_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 2, 3),
            nn.Sigmoid(),
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        positions = input[..., :3]
        view_directions = input[..., 3:]

        encoded_positions = positional_encoding(positions, L=10)
        encoded_views = positional_encoding(view_directions, L=4)

        x = self.input_block(encoded_positions)
        x = self.preskip_block(x)
        x = torch.cat([x, encoded_positions], dim=-1)
        x = self.skip_block(x)
        x = self.postskip_block(x)

        sigma = self.density_block(x)
        x = self.prefinal_linear(x)
        x = torch.cat([x, encoded_views], dim=-1)
        color = self.color_block(x)

        return torch.cat([sigma, color], dim=-1)


# %%

data = np.load("tiny_nerf_data.npz")
focal_length = data["focal"].item()
images = data["images"]
poses = data["poses"]
print(f"images.shape: {images.shape}")
print(f"poses.shape: {poses.shape}")
print(f"focal_length: {focal_length}")


# %%
# H, W = images.shape[1:3]
# _img, _pose = images[101].copy(), poses[101].copy()
# plt.axis("off")
# plt.imshow(_img)
# plt.show()
# print(_pose)

# %%
# Training


def train(images: np.ndarray, poses: np.ndarray, focal_length: float):
    model = NeRF().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

    num_iterations = 1000
    num_samples = 64
    plot_interval = 50

    H, W = images.shape[1:3]

    images = torch.from_numpy(images).float().to(device)
    poses = torch.from_numpy(poses).float().to(device)

    for i in range(num_iterations):
        idx = np.random.randint(0, images.shape[0])
        image = images[idx]
        pose = poses[idx]

        ray_origins_all, ray_directions_all = get_rays(H, W, focal_length, pose)
        #
        # SAMPLE ONLY A FEW RAYS
        num_rays = 512  # try 128–1024 depending on GPU
        indices = torch.randint(0, H * W, (num_rays,), device=device)

        ray_origins = ray_origins_all[indices]
        ray_directions = ray_directions_all[indices]

        target_rgb = image.view(-1, 3)[indices]

        optimizer.zero_grad()

        rgb_map, depth_map, acc_map = render_rays(
            model,
            ray_origins,
            ray_directions,
            near=2.0,
            far=6.0,
            num_samples=num_samples,
        )
        # rgb_map = rgb_map.view(H, W, 3)

        loss = criterion(rgb_map, target_rgb)

        loss.backward()
        optimizer.step()

        if i % plot_interval == 0:
            print(f"Iteration {i}: Loss = {loss.item():.4f}")
            plt.imshow(rgb_map.detach().cpu().numpy())
            plt.axis("off")
            plt.show()

    return model


train(images, poses, focal_length)

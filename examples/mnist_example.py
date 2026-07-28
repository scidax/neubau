# Install optional dependencies with: poetry install --with examples

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from baukasten_core.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    build_moe_image_classifier,
)
from baukasten_core.visualization import render_graph_tree, summarize_network


def main() -> None:
    """Train and evaluate a small MoE image classifier on MNIST using only PyTorch tooling."""

    torch.manual_seed(0)
    batch_size = 128
    num_epochs = 3
    image_size = (28, 28)
    patch_size = 7
    patch_count = (image_size[0] // patch_size) * (image_size[1] // patch_size)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    data_root = Path(__file__).resolve().parents[1] / ".data"
    train_dataset = datasets.MNIST(
        root=data_root,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=data_root,
        train=False,
        download=True,
        transform=transform,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    model_spec = ModelFactorySpec(
        image_size=image_size,
        patch_size=patch_size,
        in_channels=1,
        num_classes=10,
        d_model=32,
        num_heads=4,
        d_ff=64,
    )
    network = build_moe_image_classifier(
        MoeFactorySpec(base=model_spec, num_experts=2)
    ).to(device)
    summarize_network(network)

    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(1, num_epochs + 1):
        network.train()
        training_loss = 0.0
        correct_predictions = 0
        sample_count = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            pad_mask = torch.zeros(
                images.shape[0],
                patch_count,
                dtype=torch.bool,
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)
            logits = network(image=images, pad_mask=pad_mask)["output"]
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            training_loss += loss.item() * labels.shape[0]
            correct_predictions += (logits.argmax(dim=1) == labels).sum().item()
            sample_count += labels.shape[0]

        print(
            f"Epoch {epoch}/{num_epochs}: "
            f"loss={training_loss / sample_count:.4f}, "
            f"accuracy={100 * correct_predictions / sample_count:.2f}%"
        )

    network.eval()
    correct_predictions = 0
    sample_count = 0
    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            pad_mask = torch.zeros(
                images.shape[0],
                patch_count,
                dtype=torch.bool,
                device=device,
            )
            logits = network(image=images, pad_mask=pad_mask)["output"]
            correct_predictions += (logits.argmax(dim=1) == labels).sum().item()
            sample_count += labels.shape[0]

    print(f"Test accuracy: {100 * correct_predictions / sample_count:.2f}%")
    print(render_graph_tree(network.export_graph_repr()))


if __name__ == "__main__":
    main()

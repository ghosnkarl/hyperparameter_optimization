import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.utils.progressbar import NestedProgressBar
from src.utils.helpers import set_seed, get_dataset_dataloaders
from src.models.simpleCNN import SimpleCNN
from typing import Tuple
from src.utils.helpers import evaluate_metrics


def train_epoch(
    model: nn.Module,
    train_dataloader: DataLoader,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    pbar: NestedProgressBar,
) -> Tuple[float, float]:
    """
    Trains the model for one epoch and returns the average loss and accuracy.

    Args:
            model (nn.Module): The neural network model to train.
            train_dataloader (DataLoader): DataLoader for the training dataset.
            optimizer (optim.Optimizer): The optimizer for updating model parameters.
            loss_fn (nn.Module): The loss function to compute the training loss.
            device (torch.device): The device to perform computations on.
            pbar (NestedProgressBar): An instance of the NestedProgressBar for tracking progress.
    Returns:
            Tuple[float, float]: A tuple containing the average loss and accuracy for the epoch.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(train_dataloader):
        # Update the batch progress bar
        pbar.update_batch(batch_idx + 1)

        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        # Accumulate the loss for the epoch
        running_loss += loss.item() * inputs.size(0)
        # Get the predicted class with the highest score
        _, predicted = outputs.max(1)
        # Update the total number of samples
        total += labels.size(0)
        # Update the number of correctly classified samples
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def train_model(
    model: nn.Module,
    train_dataloader: DataLoader,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    n_epochs: int,
):
    """
    Trains the model for a specified number of epochs and tracks progress.

    Args:
            model (nn.Module): The neural network model to train.
            train_dataloader (DataLoader): DataLoader for the training dataset.
            optimizer (optim.Optimizer): The optimizer for updating model parameters.
            loss_fn (nn.Module): The loss function to compute the training loss.
            device (torch.device): The device to perform computations on.
            n_epochs (int): The number of epochs to train the model.
    """

    pbar = NestedProgressBar(
        total_epochs=n_epochs,
        total_batches=len(train_dataloader),
        epoch_message_freq=5,
        mode="train",
    )

    for epoch in range(n_epochs):
        pbar.update_epoch(epoch + 1)

        train_loss, _ = train_epoch(
            model=model,
            train_dataloader=train_dataloader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            pbar=pbar,
        )

        pbar.maybe_log_epoch(
            epoch + 1,
            message=f"Epoch {epoch + 1} | Train Loss: {train_loss:.4f}",
        )

    pbar.close("Training Complete!")


def train_and_evaluate_metrics(
    learning_rate: float,
    device: torch.device,
    n_epochs: int = 25,
    batch_size: int = 128,
) -> Tuple[float, float, float, float]:
    set_seed(42)

    model = SimpleCNN().to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_dataloader, val_dataloader = get_dataset_dataloaders(batch_size=batch_size)

    train_model(
        model=model,
        train_dataloader=train_dataloader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        n_epochs=n_epochs,
    )

    accuracy, precision, recall, f1_score = evaluate_metrics(
        model=model, val_loader=val_dataloader, device=device
    )

    print(
        f"Learning Rate: {learning_rate} - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1_score:.4f}"
    )

    return accuracy, precision, recall, f1_score

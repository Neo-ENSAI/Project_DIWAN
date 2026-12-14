import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from dotenv import load_dotenv
from matplotlib.colors import ListedColormap, Normalize
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.model.diffusion_train import Diffusion, DiffusionSchedule, DiffusionTrainer
from src.model.minimal_diffunet import diffUNet
from src.utils.data_loading import loading_data
from src.utils.data_management import CustomDataset


def plot_hs_comparison(hs_real, hs_generated, output_path):
    # Les deux images sont dans l'échelle de dose d'origine.
    vmin = min(hs_real.min(), hs_generated.min())
    vmax = max(hs_real.max(), hs_generated.max())
    color_scale = Normalize(vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, image, title in zip(
        axes, (hs_real, hs_generated), ("HS réelle", "HS générée")
    ):
        dose_map = ax.imshow(image, cmap="viridis", norm=color_scale, interpolation="none")
        ax.set_title(title)
        ax.set_axis_off()
    fig.colorbar(dose_map, ax=axes, label="Dose (échelle d’origine)")
    fig.savefig(output_path, dpi=150)
    print(f"Comparaison enregistrée dans {output_path}")
    plt.show()
    plt.close(fig)


def compare_checkpoint(args, device):
    checkpoint_path = Path(args.compare)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = diffUNet(in_channels=3, out_ch=1).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    schedule = DiffusionSchedule(checkpoint["schedule"], checkpoint["timesteps"])
    trainer = DiffusionTrainer(Diffusion(schedule, model), optimizer=None, device=device)
    trainer.lower = checkpoint["normalization_lower"].to(device)
    trainer.span = checkpoint["normalization_span"].to(device)

    sample_paths = sorted(Path(args.data).glob("sample_*"))
    if len(sample_paths) < 3:
        raise ValueError("Le dossier doit contenir au moins trois simulations.")
    _, test_paths = train_test_split(sample_paths, train_size=0.8, random_state=42)
    data = loading_data(args.data, sample_paths=test_paths[:args.images])
    dataset = CustomDataset(np.array(data[["LS", "CT"]]), np.array(data[["HS"]]))
    loader = DataLoader(dataset, batch_size=args.batch_size)

    conditions, references, predictions = [], [], []
    for condition, hs in loader:
        conditions.append(condition)
        references.append(hs[:, 0])
        predictions.append(trainer.sample(condition)[:, 0].cpu())
        print(f"Lot {len(predictions)}/{len(loader)} généré sur {device}", flush=True)

    inputs = torch.cat(conditions).numpy()
    real = torch.cat(references).numpy()
    generated = torch.cat(predictions).numpy()
    top = plt.get_cmap("viridis").resampled(64)
    bottom = plt.get_cmap("plasma").resampled(960)
    colors = np.vstack((top(np.linspace(0, 1, 64)), bottom(np.linspace(1, 0, 960))))
    monte_carlo = ListedColormap(colors, name="MonteCarlo")

    fig, axes = plt.subplots(len(real), 4, figsize=(11, 2.45 * len(real)),
                             squeeze=False, layout="constrained")
    titles = ("Entrée CT", "Entrée LS", "HS réelle", "HS générée")
    for ax, title in zip(axes[0], titles):
        ax.set_title(title)
    for row, sample_name, condition, hs, estimate in zip(
        axes, data["sample"], inputs, real, generated
    ):
        images = (condition[0], condition[1], hs, estimate)
        dose_scale = Normalize(
            vmin=min(image.min() for image in images),
            vmax=max(image.max() for image in images),
        )
        for ax, image in zip(row, images):
            dose_map = ax.imshow(image, cmap=monte_carlo, norm=dose_scale, interpolation="none")
        fig.colorbar(dose_map, ax=row)
        row[0].set_ylabel(sample_name)
        for ax in row:
            ax.set(xticks=[], yticks=[])

    output_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_test_{len(real)}_comparaisons.png")
    fig.savefig(output_path, dpi=150)
    print(f"Comparaisons enregistrées dans {output_path}", flush=True)
    if not args.no_show:
        plt.show()
    plt.close(fig)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Entraîner ou évaluer le DDPM conditionnel CT/LS → HS.")
    parser.add_argument("--data", default=os.environ.get("MC_PATH"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", default="ddpm_checkpoint.pt")
    parser.add_argument("--compare", metavar="CHECKPOINT", help="Comparer des images de test sans entraîner.")
    parser.add_argument("--images", type=int, default=10, help="Nombre d’images de test à comparer.")
    parser.add_argument("--no-show", action="store_true", help="Enregistrer la figure sans ouvrir de fenêtre.")
    args = parser.parse_args()
    if not args.data:
        parser.error("Indique le dossier des simulations avec --data ou MC_PATH.")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs et --batch-size doivent être positifs.")
    if args.images < 1:
        parser.error("--images doit être positif.")
    if args.compare and not Path(args.compare).is_file():
        parser.error("Le checkpoint indiqué avec --compare est introuvable.")
    if not args.compare and os.path.exists(args.output):
        parser.error("Le checkpoint existe déjà. Choisis un nouveau chemin avec --output.")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if args.compare:
        compare_checkpoint(args, device)
        return

    data = loading_data(args.data)
    if len(data) < 3:
        parser.error("Il faut au moins trois simulations pour les jeux train, validation et test.")

    conditions = np.array(data[["LS", "CT"]])
    targets = np.array(data[["HS"]])
    train_val_x, test_x, train_val_y, test_y = train_test_split(
        conditions, targets, train_size=0.8, random_state=42
    )
    train_x, val_x, train_y, val_y = train_test_split(
        train_val_x, train_val_y, train_size=0.8, random_state=43
    )
    train_loader = DataLoader(
        CustomDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(CustomDataset(val_x, val_y), batch_size=args.batch_size)

    model = diffUNet(in_channels=3, out_ch=1).to(device)
    schedule = DiffusionSchedule("linear", 1000)
    diffusion = Diffusion(schedule, model)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    trainer = DiffusionTrainer(diffusion, optimizer, device)

    print(f"Appareil {device} | train {len(train_x)} | validation {len(val_x)}", flush=True)
    trainer.fit(train_loader, val_loader, epochs=args.epochs)
    with open(args.output, "xb") as checkpoint:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "normalization_lower": trainer.lower.cpu(),
                "normalization_span": trainer.span.cpu(),
                "schedule": "linear",
                "timesteps": schedule.T,
            },
            checkpoint,
        )
    print(f"Checkpoint enregistré dans {args.output}")

    condition, hs_real = CustomDataset(test_x, test_y)[0]
    hs_generated = trainer.sample(condition.unsqueeze(0))[0, 0].cpu().numpy()
    checkpoint_path = Path(args.output)
    comparison_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_comparaison.png")
    plot_hs_comparison(hs_real[0].numpy(), hs_generated, comparison_path)


if __name__ == "__main__":
    main()

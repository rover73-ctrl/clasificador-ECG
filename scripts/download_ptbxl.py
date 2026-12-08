"""Descarga y extrae el dataset oficial PTB-XL v1.0.3 desde PhysioNet."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

PTBXL_ZIP_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)


class _DownloadProgressBar(tqdm):
    def update_to(self, blocks: int = 1, block_size: int = 1, total_size: int | None = None) -> None:
        if total_size is not None:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def download_and_extract(output_dir: Path, keep_zip: bool = False) -> Path:
    """Descarga el archivo ZIP oficial de PTB-XL y lo extrae en ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "ptb-xl-1.0.3.zip"

    expected_csv = output_dir / "ptbxl_database.csv"
    if expected_csv.exists():
        print(f"PTB-XL ya está disponible en: {output_dir}")
        return output_dir

    if not zip_path.exists():
        print(f"Descargando PTB-XL v1.0.3 desde PhysioNet (~1.8 GB)...\nURL: {PTBXL_ZIP_URL}")
        with _DownloadProgressBar(unit="B", unit_scale=True, miniters=1, desc="ptb-xl-1.0.3.zip") as bar:
            urllib.request.urlretrieve(PTBXL_ZIP_URL, filename=zip_path, reporthook=bar.update_to)
    else:
        print(f"Usando archivo ZIP existente: {zip_path}")

    print(f"Extrayendo {zip_path} en {output_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(output_dir)

    # El ZIP oficial contiene una carpeta raíz con el nombre completo del proyecto;
    # movemos su contenido un nivel arriba para que output_dir tenga ptbxl_database.csv directamente.
    nested_csvs = list(output_dir.glob("*/ptbxl_database.csv"))
    if nested_csvs and not expected_csv.exists():
        nested_root = nested_csvs[0].parent
        for item in nested_root.iterdir():
            dest = output_dir / item.name
            if dest.exists():
                continue
            shutil.move(str(item), str(dest))
        shutil.rmtree(nested_root, ignore_errors=True)

    if not keep_zip and zip_path.exists():
        zip_path.unlink()

    if not expected_csv.exists():
        raise FileNotFoundError(
            f"No se encontró ptbxl_database.csv tras extraer en {output_dir}."
        )

    print(f"Descarga completada. Dataset listo en: {output_dir}")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Descarga PTB-XL v1.0.3 desde PhysioNet.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/ptb-xl"),
        help="Directorio destino donde se extraerá PTB-XL (por defecto: data/raw/ptb-xl).",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Conservar el archivo .zip descargado tras la extracción.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_and_extract(args.output_dir, keep_zip=args.keep_zip)


if __name__ == "__main__":
    main()

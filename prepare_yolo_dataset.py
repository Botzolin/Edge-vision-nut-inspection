from pathlib import Path, PurePosixPath
from shutil import copy2
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def main():
    root = Path(__file__).resolve().parent
    archive = root / "nut_train.zip"
    output = root / "dataset_yolo"
    if output.exists():
        raise SystemExit(f"{output} exista deja. Redenumeste-l inainte de a relua.")

    counts = {"train": 0, "val": 0}
    with ZipFile(archive) as cvat, TemporaryDirectory(dir=root) as temporary:
        dataset = Path(temporary) / output.name
        for split in counts:
            (dataset / "images" / split).mkdir(parents=True)
            (dataset / "labels" / split).mkdir(parents=True)

        members = set(cvat.namelist())
        for line in cvat.read("train.txt").decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            path = PurePosixPath(line.strip())
            parts = path.parts
            if (
                len(parts) != 7
                or parts[:4] != ("data", "images", "train", "dataset_split")
                or parts[4] not in {"train", "test"}
                or parts[5] not in {"0", "1", "2", "3", "4"}
                or path.suffix.lower() != ".jpg"
                or "\\" in str(path)
            ):
                raise SystemExit(f"Cale neasteptata in export: {line}")

            label = PurePosixPath("labels", *parts[2:]).with_suffix(".txt")
            annotation = cvat.read(str(label)).strip() if str(label) in members else b""
            if not annotation:
                # O piesa vizibila fara adnotare nu trebuie invatata drept fundal.
                print(f"Omisa (fara chenar): {path.name}")
                continue

            original = root.joinpath(*parts[3:])
            if not original.is_file():
                raise SystemExit(f"Lipseste poza originala: {original}")

            split = "train" if parts[4] == "train" else "val"
            image = dataset / "images" / split / path.name
            if image.exists():
                raise SystemExit(f"Nume de poza duplicat in {split}: {path.name}")
            copy2(original, image)
            (dataset / "labels" / split / label.name).write_bytes(annotation + b"\n")
            counts[split] += 1

        if not all(counts.values()):
            raise SystemExit("Sunt necesare poze adnotate in ambele seturi.")

        # Calea absoluta face configuratia independenta de directorul de lucru.
        yaml_root = output.as_posix().replace("'", "''")
        (dataset / "data.yaml").write_text(
            f"path: '{yaml_root}'\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n  0: good\n  1: bad\n",
            encoding="utf-8",
        )
        dataset.rename(output)

    print(f"Train: {counts['train']} poze | Val: {counts['val']} poze")
    print(f"Configuratie YOLO: {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
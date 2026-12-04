from pathlib import Path
from random import Random
from shutil import copy2
from tempfile import TemporaryDirectory


def main():
    proiect = Path(__file__).resolve().parent
    sursa = proiect / "dataset"
    destinatie = proiect / "dataset_split"
    if destinatie.exists():
        raise SystemExit(f"{destinatie} exista deja. Redenumeste folderul pentru a relua.")

    generator = Random(42)
    impartire = {}
    for clasa in map(str, range(5)):
        poze = sorted(p for p in (sursa / clasa).glob("*.jpg") if p.is_file())
        if len(poze) < 2:
            raise SystemExit(f"Clasa {clasa}: sunt necesare cel putin doua poze.")

        generator.shuffle(poze)
        nr_test = max(1, round(len(poze) * 0.25))
        impartire[clasa] = {"train": poze[nr_test:], "test": poze[:nr_test]}

    # Publica folderul rezultat doar dupa ce toate copiile au reusit.
    with TemporaryDirectory(dir=proiect) as temporar:
        rezultat = Path(temporar) / "dataset_split"
        for clasa, loturi in impartire.items():
            for lot, poze in loturi.items():
                folder = rezultat / lot / clasa
                folder.mkdir(parents=True)
                for poza in poze:
                    copy2(poza, folder / poza.name)
        rezultat.rename(destinatie)

    for clasa, loturi in impartire.items():
        print(f"Clasa {clasa}: {len(loturi['train'])} train, {len(loturi['test'])} test")
    print(f"Impartire salvata in {destinatie}")


if __name__ == "__main__":
    main()
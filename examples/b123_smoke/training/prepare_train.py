"""Build a local training manifest from the published 10-paper smoke split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
NEURIPS_INDEX = "https://neurips.cc/static/virtual/data/neurips-2025-orals-posters.json"
POSTER_PATH = "/virtual/2025/poster/"


def download_abstracts(samples):
    request = Request(NEURIPS_INDEX, headers={"User-Agent": "figure_agent training data"})
    with urlopen(request, timeout=120) as response:
        papers = json.load(response)["results"]
    abstracts = {}
    for sample in samples:
        poster = POSTER_PATH + sample["poster"]
        for paper in papers:
            if paper.get("virtualsite_url") != poster:
                continue
            abstract = (paper.get("abstract") or "").strip()
            if sha256(abstract.encode("utf-8")).hexdigest() == sample["abstract_sha256"]:
                abstracts[sample["id"]] = abstract
                break
        else:
            raise ValueError(f"{sample['id']}: official abstract did not match the smoke-run checksum")
    return abstracts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--without-abstracts", action="store_true", help="offline mode")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    samples = json.loads((HERE / "samples.json").read_text(encoding="utf-8"))
    try:
        abstracts = {} if args.without_abstracts else download_abstracts(samples)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not restore abstracts: {error}\nUse --without-abstracts for offline training.\n")

    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for sample in samples:
        sample_id = sample["id"]
        relative = Path("train", sample_id)
        source = HERE / relative
        destination = args.out / relative
        destination.mkdir(parents=True)
        for name in ("content.md", "caption.txt", "reference.jpg"):
            copyfile(source / name, destination / name)
        row = {
            "id": sample_id,
            "split": "train",
            "category": sample["category"],
            "content": (source / "content.md").read_text(encoding="utf-8"),
            "visual_intent": (source / "caption.txt").read_text(encoding="utf-8"),
            "gt_image": (relative / "reference.jpg").as_posix(),
            "abstract_source_url": "https://neurips.cc" + POSTER_PATH + sample["poster"],
        }
        if sample_id in abstracts:
            row["abstract"] = abstracts[sample_id]
            (destination / "abstract.md").write_bytes(abstracts[sample_id].encode("utf-8"))
        rows.append(row)
    manifest = args.out / "train.json"
    manifest.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} training samples: {manifest}")


if __name__ == "__main__":
    main()

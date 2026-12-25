"""Put the files of the release archives in the right folders of the repository.
    python scripts/unpack_release.py predictions.zip networks.zip heart_rate_spectra.zip
Archives made before the folders were renamed (revision_r2/runs, runs_hr) are accepted too. Existing files are kept unless --force is given.
"""
import argparse
import os
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RENAMED = [("revision_r2/runs/", "results/networks/"), ("runs_hr/", "results/hr_networks/")]
ALLOWED = ("results/", "data/")


def target(name):
    name = name.replace("\\", "/")
    for old, new in RENAMED:
        if name.startswith(old):
            name = new + name[len(old):]
    return name.replace("letter_numbers.json", "paper_numbers.json")


def unpack(path, root=ROOT, force=False):
    """-> (number of files written, number of files kept)"""
    done = kept = 0
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            t = target(i.filename)
            if not t.startswith(ALLOWED) or ".." in t.split("/"):
                raise SystemExit(f"{path}: unexpected file {i.filename}")
            dest = os.path.join(root, *t.split("/"))
            if os.path.exists(dest) and not force:
                kept += 1
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(i) as src, open(dest + ".part", "wb") as out:
                shutil.copyfileobj(src, out)
            os.replace(dest + ".part", dest)
            done += 1
    return done, kept


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archives", nargs="+")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    a = ap.parse_args()
    for p in a.archives:
        print(p, "files written: %d, already there: %d" % unpack(p, force=a.force))

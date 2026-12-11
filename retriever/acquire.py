"""Download the source graphs of the training buildings into runs/data/ttl.

  BuildGraph (BG_*)        Zenodo record 20015123, buildings.zip
  Mortar Brick buildings   https://brickschema.org/ttl/mortar/<id>.ttl
  Brick reference models   Brick repository examples (tag v1.4.4, v1.5.0-rc1 if absent there)
  ASHRAE 223P models       open223 models repository, compiled form (<id>.compiled.ttl)

The questions and gold SPARQL queries of these buildings come from the Build2SPARQL v1.0 release, which is
expected in data/Build2SPARQL_v1.0 (one JSON file per building).

python -m retriever.acquire [--buildings training]
"""
import argparse
import io
import time
import urllib.request
import zipfile
from pathlib import Path

from retriever import paths

MORTAR = "https://brickschema.org/ttl/mortar/{}.ttl"
OPEN223_COMPILED = "https://raw.githubusercontent.com/open223/models.open223.info/main/models/compiled/{}.ttl"
BRICK_RAW = "https://raw.githubusercontent.com/BrickSchema/Brick/{}/{}"
BRICK_TAGS = ("v1.4.4", "v1.5.0-rc1")
BUILDGRAPH_ZIP = "https://zenodo.org/api/records/20015123/files/buildings.zip/content"
BRICK_EXAMPLES = {
    "air_quality_sensor_example": "examples/air_quality_sensors/air_quality_sensor_example.ttl",
    "apartment": "examples/simple_apartment/apartment.ttl",
    "building_meter": "examples/building_meter/building_meter.ttl",
    "chiller-plant": "examples/chiller-system/chiller-plant.ttl",
    "controller": "examples/controller/controller.ttl",
    "main-and-submeter": "examples/submeter_hierarchies/main-and-submeter.ttl",
    "multiple-submeters": "examples/submeter_hierarchies/multiple-submeters.ttl",
    "single-meter": "examples/submeter_hierarchies/single-meter.ttl",
    "virtual-meter": "examples/submeter_hierarchies/virtual-meter.ttl",
    "rvav": "examples/connections/rvav.ttl",
    "solar_array": "examples/solar_array/solar_array.ttl",
    "rice_brick": "examples/rice_brick.ttl",
    "soda_brick": "examples/soda_brick.ttl",
    "g36-ahu-a9": "examples/g36/g36-ahu-a9.ttl",
    "g36-combined-ahu-vav": "examples/g36/g36-combined-ahu-vav.ttl",
    "g36-vav-a2": "examples/g36/g36-vav-a2.ttl",
}
OPEN223_FILE = {"IBAL": "NIST-IBAL"}


def fetch(url, retries=3):
    err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "graph-retriever-data/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:
            err = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"{url}: {err}")


def download(b, dst, zip_cache):
    if b.startswith("BG_"):
        if "zip" not in zip_cache:
            print("downloading BuildGraph buildings.zip ...", flush=True)
            z = zipfile.ZipFile(io.BytesIO(fetch(BUILDGRAPH_ZIP)))
            zip_cache["zip"] = (z, {Path(n).stem: n for n in z.namelist() if n.endswith(".ttl")})
        z, names = zip_cache["zip"]
        dst.write_bytes(z.read(names[b]))
    elif paths.stratum(b) == "s223":
        dst.write_bytes(fetch(OPEN223_COMPILED.format(OPEN223_FILE.get(b, b))))
    elif b in BRICK_EXAMPLES:
        for tag in BRICK_TAGS:
            try:
                dst.write_bytes(fetch(BRICK_RAW.format(tag, BRICK_EXAMPLES[b]), retries=1))
                return
            except RuntimeError:
                continue
        raise RuntimeError(f"{b}: not found in Brick {BRICK_TAGS}")
    else:
        dst.write_bytes(fetch(MORTAR.format(b)))


def main(buildings):
    paths.TTL_DIR.mkdir(parents=True, exist_ok=True)
    zip_cache, failed = {}, []
    for b in buildings:
        dst = paths.ttl(b)
        if dst.exists() and dst.stat().st_size > 0:
            continue
        try:
            download(b, dst, zip_cache)
        except Exception as e:
            failed.append(b)
            print(f"FAIL {b}: {e}", flush=True)
    missing = [b for b in buildings if not (paths.B2S_DIR / f"{b}.json").exists()]
    print(f"{len(buildings) - len(failed)}/{len(buildings)} graphs in {paths.TTL_DIR}")
    if missing:
        print(f"Build2SPARQL files missing in {paths.B2S_DIR} for {len(missing)} buildings: {missing[:5]} ...")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", nargs="*", default=["training"])
    a = ap.parse_args()
    main(paths.expand(a.buildings))

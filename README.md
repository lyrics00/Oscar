# Oscar

Sorts dropped items into trash, recycling or compost by scanning their barcodes with M5Stack Unit QRCode (U173) scanners on a Raspberry Pi 5. Run everything from the project root.

## Layout

| Folder | Contents |
|---|---|
| `scanning/` | `qrcode_unit` (I2C driver for one scanner), `break_beam` (IR break-beam sensor that notices an item dropping) and `categories` (loads `data/barcode_items.json`: barcode → product name and trash/recycling/compost) |
| `pipelines/` | `barcode_pipeline`: polls the scanners, looks each code up, prints it and logs it to `output/barcode/scans.jsonl` |
| `data/` | `barcode_items.json`, the barcode → product and category table |
| `analysis/` | `barcode_render`: redraws a photographed UPC/EAN barcode cleanly (for making test barcodes) |
| `barcode_data/` | sample barcode photos in `input/`, rendered results in `output/` |
| `cloud/`, `server/`, `client/` | kept for the cloud deployment; the code itself lives on the `cloud` branch |

## Raspberry Pi setup

On a Raspberry Pi 5, install the system libraries needed to build `lgpio`,
then install the project requirements into your existing virtual environment.
`python3-lgpio` is the Debian package name; `lgpio` is the PyPI package name
used in `requirements.txt`.

```
sudo apt install python3-dev swig liblgpio-dev
.venv/bin/python -m pip install -r requirements.txt
```

This keeps the GPIO backend inside the isolated `.venv`; no new environment
or system-site-package access is needed.

## Running

```
python -m pipelines.barcode_pipeline          # on the Pi, with the scanners plugged in
python -m scanning.qrcode_unit --bus 1        # test one scanner: prints what it scans
python -m scanning.break_beam                 # test the break-beam sensor: block the beam
python -m analysis.barcode_render photo.jpg   # redraw a barcode photo
```

Set each scanner's bus and address in `SCANNERS` at the top of `pipelines/barcode_pipeline.py`.

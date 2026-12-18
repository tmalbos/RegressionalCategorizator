# Teach the program to make a map

You give the program map files and a list of categories. You look at a few places and tell it which category each one belongs to. It learns from your answers and uses them to classify the rest of the map.

## 1. Set it up

Install Python 3.12. Open **PowerShell** in the project folder, where `main.py` is. For a fresh setup, paste these commands one line at a time.

```powershell
python -m venv .venv
$classifierPython = '.\.venv\Scripts\python.exe'
& $classifierPython -m pip install numpy scipy rasterio pandas scikit-learn pyproj pyyaml joblib statsmodels
& $classifierPython main.py --help
```

If you already have a working `.venv`, run just the second and fourth lines. Keep using this PowerShell window, or set `$classifierPython` again when you open a new one.

**Try the demo first.** This makes pretend maps and picks the demo settings file.

```powershell
& $classifierPython tests/make_synthetic_data.py
$domainConfig = 'domains/toy_nominal/domain.yaml'
```

The demo shows locations as `geo:LAT,LON`. Enter practice answers, or open `runs/synthetic/toy_nominal/truth.tif` in a map viewer to look them up. The numbers `1` through `4` in that file mean `A` through `D`.

**For your own maps**, create `domains/my_project/domain.yaml` and paste this example. GeoTIFFs are `.tif` files that know where they belong on a map. Replace the sample path and category names with yours.

```yaml
name: my_project
output_dir: runs/my_project
layers:
  - name: measurement
    path: D:/MyMaps/measurement.tif
    kind: continuous
grid:
  reference_layer: measurement
categories:
  names: [low, high]
  ordered: true
pool:
  size: 10000
  seed: 42
  min_point_spacing_m: 0
evidence:
  use_mock: true
```

Use `continuous` for a measurement and `categorical` for numbered groups. Add another `layers` entry for each additional map. Use `ordered: true` for categories in order from lowest to highest, or `false` for categories with no ranking. Give each new project its own `output_dir`, where it saves your work.

`use_mock: true` lets you look up the displayed coordinates yourself in a map or other reference you trust. To show your own evidence links, copy [`evidence.py`](domains/toy_nominal/evidence.py) into your project’s domain folder, fill in `find_valid_evidence`, and set `module: evidence.py` and `use_mock: false` under `evidence`. The function returns the latitude, longitude, and link for the place you’ll judge, or `None` if it finds nothing usable.

```powershell
$domainConfig = 'domains/my_project/domain.yaml'
```

## 2. Prepare, label, repeat, export

1. **Prepare your maps.** `init` lines up the input maps and saves a list of places it can ask you about. Run it again if you change your input maps.

   ```powershell
   & $classifierPython main.py init --config $domainConfig
   ```

2. **Label a few places.** `next` shows up to five locations. For each one, open its evidence or look up the coordinates. Type the category name or its number, then press Enter. Type `s` to skip a place you can’t judge. Type `q` to pause. Each answer saves immediately, and `next` resumes where you left off.

   ```powershell
   & $classifierPython main.py next --config $domainConfig
   ```

3. **Repeat.** After each group of answers, the program prints its best rule so far. The next group includes places where it’s unsure. Run `next` again while it says `CONTINUE` and has places left. `CONVERGED` means its recent guesses agreed with you often enough. `FAILING` means the rule is struggling, and `STOP` means the batch limit was reached. You can check progress or correct a label at any time. Replace `POINT_ID` with the ID printed next to the place.

   ```powershell
   & $classifierPython main.py status --config $domainConfig
   & $classifierPython main.py relabel POINT_ID --config $domainConfig
   ```

4. **Export the map.** Once you’ve finished a group with at least one label, `report` can export the latest rule and use it to assign a category to each usable pixel.

   ```powershell
   & $classifierPython main.py report --config $domainConfig
   ```

   Open the `report` folder inside your `output_dir`, such as `runs/my_project/report`. `classified_map.tif` is your new map, `rule.txt` explains how the program decided, and `summary.txt` shows how well it did and what the numbers on the map mean.

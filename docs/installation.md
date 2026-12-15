# Installation

`multilift` needs Python 3.11 or newer and is tested on 3.11 to 3.15.

```shell
pip install multilift
```

Or add it to a Poetry project:

```shell
poetry add multilift
```

This installs LightGBM, scikit-learn, pandas, NumPy, SciPy, SHAP, matplotlib and joblib.

## LightGBM on Linux and macOS

LightGBM needs the OpenMP runtime. Most systems have it; if importing `lightgbm` fails with
an error about `libgomp` or `libomp`, install it:

```shell
# Debian / Ubuntu
sudo apt-get install libgomp1

# macOS (Homebrew)
brew install libomp
```

## Check the install

```python
import multilift

print(multilift.__version__)
```

## From source

To work on `multilift` itself, see the
[contributing guide](https://github.com/intuit/multilift/blob/main/CONTRIBUTING.md):

```shell
git clone https://github.com/intuit/multilift.git
cd multilift
make setup   # poetry lock && poetry install --all-groups
make test
```

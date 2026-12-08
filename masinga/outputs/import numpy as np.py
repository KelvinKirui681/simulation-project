import numpy as np

with np.load("masinga/outputs/_base_annual.npz") as data:
    print(data.files)
    annual_GWh = data["annual_GWh"]
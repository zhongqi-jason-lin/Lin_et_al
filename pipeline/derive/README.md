# The values of Data S1 to S10

The scripts here make the values of the paper's data files from the outputs of `01_image_processing/`, `03_measurements/` and the manual annotations. They
also cut the images that the figures show. They make the values of 64 sheets (of 111) and write each as a CSV file. Every sheet of values that the plots and
tests need is among them. The other 47 hold the index values printed in Fig. 4I and fig. S4J and also averages, curves, counts and values per mouse of
the same measurements.

- `<figure>/`: one script per panel or measure. `sheets.py` arranges the values like the sheets of the data files.
- `common/`: code that several figures share.

```
conda env create -f pipeline/derive/environment.lock.yml    # lin-etal-derive
conda activate lin-etal-derive
LIN_DATA_ROOT=<data root> python -B pipeline/derive/run.py Fig4 out/derive --data-s <data files>
```

The run says for each sheet whether its values are the same as in the Excel file (within 0.00001 of the largest value of the column). Each script names its
inputs and its rule at its top. The inputs are available on request.

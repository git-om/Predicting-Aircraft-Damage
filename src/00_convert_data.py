"""
Step 0: convert the FAA Excel file to a parquet file.

The Excel file from the FAA website is ~160 MB and takes several minutes to
read with pandas every time. I read it once here and save it as parquet so
the other scripts load in a few seconds.

Run from the project root:
    python src/00_convert_data.py
"""
import time
import pandas as pd

XLSX_PATH = "data/Public.xlsx"
PARQUET_PATH = "data/strikes.parquet"

start = time.time()
print("Reading", XLSX_PATH, "(this is slow, a few minutes)...")
# read everything as string first because some columns have mixed types
df = pd.read_excel(XLSX_PATH, dtype=str, engine="openpyxl")
print("Done reading in %.1f sec" % (time.time() - start))
print("Shape:", df.shape)

# empty strings -> NaN so missing values are consistent
df = df.replace({"": None, " ": None})
df.to_parquet(PARQUET_PATH, index=False)
print("Saved to", PARQUET_PATH)

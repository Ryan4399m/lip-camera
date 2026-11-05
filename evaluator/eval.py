import pandas as pd
import numpy as np

# Load the CSV file into a DataFrame
df = pd.read_csv('/home/karlo/CMPT201Sandbox/research/lip-camera/evaluator/csvFIles/brow_positions.csv')

vertex_matrix = df.iloc[:, 3:]  

for i in range(len(df.columns) - 3):
    if (i+1)%3 != 0:
        np.vstack((vertex_matrix, df.iloc[:, i+3]))

# View the first 5 rows
print(df.head())
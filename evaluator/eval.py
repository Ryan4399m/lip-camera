import pandas as pd
import numpy as np

# Load the CSV file into a DataFrame
df1 = pd.read_csv('/home/karlo/sandBox/research/lip-camera/evaluator/csvFIles/brow_positions.csv')
df2 = pd.read_csv()


rows1, cols1 = df1.shape
rows2, cols2 = df2.shape

vertex_matrix1 = df1.iloc[:, 3:].to_numpy(dtype=float)
vertex_matrix2 = df2.iloc[:, 3:].to_numpy(dtype=float)

direction_matrix = np.zeros((rows-1, cols-3))


for i in range(rows-1):
    A = np.array(vertex_matrix[i])
    B = np.array(vertex_matrix[i+1])

    direction = B-A
    v_norm = np.linalg.norm(direction)

    if v_norm != 0:
        direction_matrix[i] = direction / v_norm
    

# Save direction matrix to CSV
direction_df = pd.DataFrame(direction_matrix)
direction_df.to_csv('brow_directions.csv', index=False, header=False)

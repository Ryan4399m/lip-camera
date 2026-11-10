import pandas as pd
import numpy as np

# Load the CSV file into a DataFrame
ref = pd.read_csv('/home/karlo/CMPT201Sandbox/research/lip-camera/evaluator/csvFIles/brow_positionsRef.csv')
sim = pd.read_csv('/home/karlo/CMPT201Sandbox/research/lip-camera/evaluator/csvFIles/brow_positionsSim2.csv')


rows1, cols1 = ref.shape
rows2, cols2 = sim.shape

frames = rows1 - 1
if rows1 > rows2:
    frames = rows2 - 1
    
time1 = ref.iloc[rows1-1, 2] / 1000 # gets total time in seconds
time2 = ref.iloc[rows1-1, 2] / 1000


vertex_matrix1 = ref.iloc[:, 3:].to_numpy(dtype=float)
vertex_matrix2 = sim.iloc[:, 3:].to_numpy(dtype=float)

direction_matrix1 = np.zeros((rows1-1, cols1-3))
direction_matrix2 = np.zeros((rows2-1, cols2-3))


for i in range(rows1-1):
    A = np.array(vertex_matrix1[i])
    B = np.array(vertex_matrix1[i+1])

    direction = B-A
    v_norm = np.linalg.norm(direction)

    if v_norm != 0:
        direction_matrix1[i] = direction / v_norm
        
for i in range(rows2-1):
    A = np.array(vertex_matrix2[i])
    B = np.array(vertex_matrix2[i+1])

    direction = B-A
    v_norm = np.linalg.norm(direction)

    if v_norm != 0:
        direction_matrix2[i] = direction / v_norm
    

# Save direction matrix to CSV
direction_df1 = pd.DataFrame(direction_matrix1)
direction_df2 = pd.DataFrame(direction_matrix2)

direction_df1.to_csv('brow_directionsRef.csv', index=False, header=False)
direction_df2.to_csv('brow_directionsSim2.csv', index=False, header=False)

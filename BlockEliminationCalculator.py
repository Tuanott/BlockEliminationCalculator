import numpy as np

# Get Row Column
rows = int(input("Enter the number of rows: "))
cols = int(input("Enter the number of columns: "))

matrix = []

print("Enter the entries row-wise:")

# Loop through rows
for i in range(rows):
    row = []
    for j in range(cols):
        print(f"input Row {i+1} Column {j+1}")
        row.append(int(input()))
    matrix.append(row)

# Convert list of lists into a numpy array
np_matrix = np.array(matrix)

# Print the numpy matrix
print("\nThe matrix is:")
print(np_matrix)

###############################

def check_and_swap_pivot(matrix):
    """Ensure matrix is in row echelon form by swapping rows and normalizing pivots."""
    matrix = np.array(matrix, dtype=float)  # Use float for accurate computations
    n, m = matrix.shape  # Get dimensions
    
    # Step through each row/column to enforce row echelon form
    for i in range(min(n, m)):
        # Find the row with the largest absolute value for the pivot (to improve numerical stability)
        max_row = np.argmax(np.abs(matrix[i:, i])) + i
        
        # Swap if necessary to move the row with a valid pivot
        if matrix[max_row, i] != 0:
            matrix[[i, max_row]] = matrix[[max_row, i]]  # Swap the rows if max_row isn't the current row
            #print(f"Swapped row {i + 1} with row {max_row + 1} for pivot.")
        
        # Normalize the row to make the pivot equal to 1
        if matrix[i, i] != 0:
            matrix[i] = matrix[i] / matrix[i, i]
        
        # Zero out elements below the pivot
        for k in range(i + 1, n):
            if matrix[k, i] != 0:
                matrix[k] = matrix[k] - matrix[k, i] * matrix[i]
    
    # Move all zero rows to the bottom (optional depending on how strict row echelon form is interpreted)
    non_zero_rows = [row for row in matrix if not np.all(row == 0)]
    zero_rows = [row for row in matrix if np.all(row == 0)]
    matrix = np.vstack(non_zero_rows + zero_rows)
    
    #print("\nMatrix in Row Echelon Form:")
    #print(np.round(matrix, 2))  # Rounded to 2 decimal places for better clarity
    
    return matrix

###############################

def inverse_matrix(A):
    A = np.array(A)
    if np.linalg.det(A) == 0:
        #print("Matrix is singular. Returning the original matrix.")
        return 0  # Return the original matrix if it's singular
    
    A_inv = np.linalg.inv(A)
    return np.round(A_inv, 2)  # Rounded to 2 decimal places

###############################

def matrix_mult(M1, M2):
    """Multiply two matrices M1 and M2 using numpy."""
    M1 = np.array(M1)
    M2 = np.array(M2)
    result = np.dot(M1, M2)
    return result

#################################

def subtract_matrices(M1, M2):
    """Subtract matrix M2 from matrix M1 using numpy."""
    M1 = np.array(M1)
    M2 = np.array(M2)
    result = M1 - M2
    return result

################################

def slice_matrixA(matrix, n):
    """Slice matrix to get top-left nxn submatrix A."""
    A = matrix[:n, :n]
    return A

################################

def slice_matrixB(matrix, n):
    """Slice matrix to get top-right submatrix B."""
    B = matrix[:n, n:]
    return B

################################

def slice_matrixC(matrix, n):
    """Slice matrix to get bottom-left submatrix C."""
    C = matrix[n:, :n]
    return C

#################################

def slice_matrixD(matrix, n):
    """Slice matrix to get bottom-right submatrix D."""
    D = matrix[n:, n:]
    return D

################################

def check_consistency(matrix):
    """Check if the system of equations is consistent or inconsistent."""
    # Augment the matrix with the last column as b
    A = matrix[:, :-1]
    b = matrix[:, -1]
    
    # Perform Gaussian elimination
    A_augmented = np.hstack([A, b.reshape(-1, 1)])
    A_augmented = np.array(A_augmented, dtype=float)
    
    rows, cols = A_augmented.shape
    
    # Apply Gaussian elimination to bring to REF
    for i in range(min(rows, cols - 1)):
        # Find the pivot row
        max_row = np.argmax(np.abs(A_augmented[i:, i])) + i
        if A_augmented[max_row, i] == 0:
            continue
        
        # Swap rows to move the pivot row to the top
        if i != max_row:
            A_augmented[[i, max_row]] = A_augmented[[max_row, i]]
        
        # Normalize the pivot row
        A_augmented[i] = A_augmented[i] / A_augmented[i, i]
        
        # Eliminate the current column from other rows
        for j in range(rows):
            if j != i:
                A_augmented[j] -= A_augmented[j, i] * A_augmented[i]
    
    # Check for inconsistency
    for row in A_augmented:
        if np.all(row[:-1] == 0) and row[-1] != 0:
            return False
    
    return True

###############################

def solve_Ax_equals_b(matrix):
    
    # Separate the coefficient matrix A and the right-hand side vector b
    A = matrix[:, :-1]
    b = matrix[:, -1]
    
    # Augment the matrix A with b to perform row reduction
    A_augmented = np.hstack([A, b.reshape(-1, 1)])
    A_augmented = np.array(A_augmented, dtype=float)
    
    #print("Initial Augmented Matrix:")
    #print(np.round(A_augmented, 2))  # Round to two decimal places
    
    rows, cols = A_augmented.shape
    pivot_columns = []
    
    # Perform Gaussian elimination to bring A to Row Echelon Form (REF)
    for i in range(min(rows, cols - 1)):
        # Check the pivot in the current column
        if A_augmented[i, i] == 0:
            #print(f"Current pivot in row {i+1} is zero. No swapping will be done.")
            continue  # Skip to the next row if pivot is zero
        
        # Record the pivot column
        pivot_columns.append(i)
        
        # Normalize the pivot row and round the results
        A_augmented[i] = np.round(A_augmented[i] / A_augmented[i, i], 2)
        
        # Eliminate the current column from other rows
        for j in range(i + 1, rows):
            A_augmented[j] = np.round(A_augmented[j] - A_augmented[j, i] * A_augmented[i], 2)
        
        #print(f"Matrix after processing row {i+1}:")
        #print(np.round(A_augmented, 2))  # Round to two decimal places
    
    # Extract the reduced matrix and right-hand side vector
    A_reduced = A_augmented[:, :-1]
    b_reduced = A_augmented[:, -1]
    
    # Identify free variables (columns without pivots)
    num_vars = A_reduced.shape[1]
    free_vars = [i for i in range(num_vars) if i not in pivot_columns]
    
    # Print information about free variables
    if free_vars:
         print(f"Free variables X: {[i + 1 for i in free_vars]}")
    
    # Initialize solution vector
    x = np.zeros(num_vars)
    
    # Handle free variables by setting them to 1
    for i in free_vars:
        x[i] = 1  # Set free variables to 1 for particular solution
    
    # Back substitution to find the other variables
    for i in range(len(pivot_columns) - 1, -1, -1):
        row = pivot_columns[i]
        sum_ax = np.round(np.dot(A_reduced[row, row+1:], x[row+1:]), 2)
        x[row] = np.round((b_reduced[row] - sum_ax) / A_reduced[row, row], 2)
    
    # Print the general solution
    print("\nSolution:")
    for i in range(num_vars):
        if i in free_vars:
            print(f"x_{i+1} = 1 (free variable)")
        else:
            print(f"x_{i+1} = {x[i]:.2f}")  # Format to two decimal places
    
    return x
################################

for n in range(1, rows):  # Start from n=1 to avoid empty slices
    
    np_matrix = check_and_swap_pivot(np_matrix.tolist())  # Convert to list for swapping
    np_matrix = np.array(np_matrix)  # Convert back to numpy array for slicing and matrix operations
    
    matrixA = slice_matrixA(np_matrix, n)
    matrixB = slice_matrixB(np_matrix, n)
    matrixC = slice_matrixC(np_matrix, n)
    matrixD = slice_matrixD(np_matrix, n)
    
    """print(f"Submatrix A (size {n}x{n}):\n", matrixA)
    print(f"Submatrix B (size {n}x{cols-n}):\n", matrixB)
    print(f"Submatrix C (size {rows-n}x{n}):\n", matrixC)
    print(f"Submatrix D (size {rows-n}x{cols-n}):\n", matrixD)"""
    
    A_invert = inverse_matrix(matrixA)
    
    matrix1 = matrix_mult(matrixC, A_invert)
    matrix2 = matrix_mult(matrix1, matrixB)
    matrix3 = subtract_matrices(matrixD, matrix2)
  
    np_matrix = np.block([[
        matrixA, matrixB],
        [np.zeros_like(matrixC), matrix3]
    ])
    #print("\nUpdated matrix after iteration:")
    #print(np_matrix)

# Solve the system Ax = b where the last column of np_matrix is b
if check_consistency(np_matrix):
    print("Consistent")
    solve_Ax_equals_b(np_matrix)
else:
    print("Inconsistent")
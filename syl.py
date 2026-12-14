import numpy as np  # for matrix algebra
import os           # for clearing the screen
import sys          # for arguments
import time         # for benchmarking
from math import comb
from math import gcd

# read arguments from command line
args = sys.argv[1:]
if 's' in args:
    SAVE = True
else:
    SAVE = False

# if SAVE, create a new log file or overwrite data 
accept = False
if SAVE:
    while accept == False:
        logname = input('SAVE mode set to True; enter a filename: ')
        try:
            log = open(f'logs/{logname}', 'x')
            accept = True
        except:
            Yn = input("Error; log name already exists. Choose a new name [Y] or overwrite [n]?: ")
            if Yn in ['n', 'N']:
                print(f'Overwriting current log file at logs/{logname}')
                log = open(f'logs/{logname}', 'w+')
                accept = True
            else:
                pass

# SavePRint takes a string and prints it
# if SAVE global var is True, saves output to a file as well
# (script asks for a filename)
def spr(string):
    print(string)
    if SAVE:
        log.write(f'{string}\n')
    return 0

# n is the dimension of the square matrix
# f is a list of coefficients, x^0 last
# g is a list of coefficients, x^0 last
def createSylvesterMatrix(g, f):
    
    time_start = time.time()
    # these definitions may appear tedious
    # for a codebase maintained by more that one person,
    # it is necessary that we start with extremely readable code
    f_submatrix_rows = []
    g_submatrix_rows = []

    f_degree = len(f) - 1
    g_degree = len(g) - 1
    dim = f_degree + g_degree

    f_submatrix_rowcount = dim - f_degree
    g_submatrix_rowcount = dim - g_degree
    # keep these as two separate for loops for now
    # obviously possible to optimize, but we are
    # prioritizing readability of code to get started
    
    # create the rows associated with f  
    for i in range(0, f_submatrix_rowcount):
        prefix_zeroes = [0] * i
        suffix_zeroes = [0] * (dim - f_degree - i - 1)
        ith_row = prefix_zeroes + f + suffix_zeroes
        f_submatrix_rows.append(ith_row)

    # create the rows associated with g
    for i in range(0, g_submatrix_rowcount):
        prefix_zeroes = [0] * i
        suffix_zeroes = [0] * (dim - g_degree - i - 1)
        ith_row = prefix_zeroes + g + suffix_zeroes
        g_submatrix_rows.append(ith_row)

    # create the list of rows
    rows = g_submatrix_rows + f_submatrix_rows
    
    # join them to create the sylvester matrix
    sylvester = np.array([rows], int)
    time_end = round(time.time() - time_start, 4)
    
    # output temporarily disabled for -i flag testing purposes
    # print(f'Sylvester matrix: \n{sylvester}')
    # print(f'Constructed Sylvester matrix in {time_end} seconds')

    return sylvester

# M is a sylvester matrix, created with the function
# createSylvesterMatrix() above
def reduceSylvesterMatrix(M):
    
    time_start = time.time()
    
    # display the matrix in the console
    # spr(f'n = {}')
    spr(f'Input matrix: \n{M}')
    
    # copy the input matrix in memory so that we do not perform
    # operations on it in-place (modifies the original matrix) 
    M_copy = np.copy(M)
    rows = M_copy[0]
    
    dim = len(rows)
    spr(f'Dimension: {dim}')
    
    # identify the line where F_n coefficients end
    # and G_n coefficients begin
    for i in range(1, dim):
        if rows[i][0] != 0:
            breakline = i
            break
        else:
            pass

    spr(f'Breakline: {breakline}, {rows[breakline]}')

    rows_below_breakline = rows[breakline:]
    spr(f'Rows below breakline: \n{rows_below_breakline}')
    # i iterates over steps    
    for i in range(0, dim - breakline + 1):
        # determine and display the constant multiple for this step
        constant = -1 * rows[breakline][i]
        spr(f'Step: {i}\nConstant: {constant}')

        # k iterates over rows per step i
        for k in range(breakline, dim):
            # condition: is row k supposed to move?
            # it is easy to see how many times a row below the breakline
            # is supposed to move; just calculate the dimension of the
            # critical submatrix (for a 2n-3 square matrix, it is n-2).
            if k + i < dim + 1:
                row_updated = rows[k] + constant * rows[k - breakline + i]
                spr(f'{k}: {rows[k]} --> {row_updated}')
                rows[k] = row_updated
            else:
                spr(f'{k}: {rows[k]} no change')
                pass

    submatrix = rows[1 - breakline:, 1 - breakline:]
    # rounding is necessary because we are using np.int32
    determinant = round(np.linalg.det(submatrix))
    time_end = round(time.time() - time_start, 4)

    spr(f'Critical submatrix: \n{submatrix}')
    spr(f'Determinant: {determinant}')
    spr(f'(computed in {time_end} seconds)')
    spr('\n')
    
    return submatrix

# requires slight modification
# only works for critical submatrices right now

def lcm(a,b):
    return a*b/gcd(a,b)

def upperTriangleSylvester(M):
   
    time_start = time.time()
    print(M)
    
    # Remove any extra dimensions from M to ensure it is 2D
    M_copy = np.squeeze(np.array(M, copy=True))
    M_copy2 = np.squeeze(np.array(M, copy=True))
   
    
    dim = M_copy.shape[0]
    spr(f'Dimension: {dim}')
    
    # Initialize breakline as None
    breakline = None
    
    # Identify the breakline where F_n coefficients end
    for i in range(1, dim):
        if M_copy[i, 0] != 0:
            breakline = i
            break

    spr(f'Breakline: {breakline}, {M_copy[breakline]}')

    det_scale = 1 # row operations of the type R_2 = 2R_2 or  R_2 = 2R_2 - R_1 scale the determinant by 2 
    sum1 = 0 
    sum2 = 0
    # Perform integer row reduction to make M upper triangular
    for b in range(breakline, dim):
        # Reduce row(b) using rows above it, up to row(b-1)
        for i in range(1, b + 1):

            if M_copy[b, i - 1] != 0:  # Only proceed if the element is non-zero
                
                # Calculate LCM of pivot and target element to ensure integer operations
                pivot = M_copy[i - 1, i - 1]
                target = M_copy[b, i - 1]
                lcm_value = lcm((pivot), (target))
                sum1 += 1 # count steps

                # Scale rows to align at the target column
                pivot_scale = lcm_value / (pivot)
                target_scale = lcm_value / (target)
                if(target_scale != 1):
                    sum2+=2
                    det_scale *= target_scale # update det_scale to reflect changes in determinant
                
                # Perform row operation to zero out the element in row(b)
                M_copy[b] = M_copy[b] * target_scale - M_copy[i - 1] * pivot_scale 
    
    determinant_orig = round(np.linalg.det(M_copy2))
    determinant_red = round(np.linalg.det(M_copy))
    print("Type 1 step: " + str(sum1))
    print("Type 2 step: " + str(sum2))
    print("Steps: " + str(sum1 + sum2))
    spr(determinant_orig)
    spr(determinant_red)
    spr(determinant_red/det_scale)
    
    return M_copy

def sumRows(M):
    rows = M.copy()
    print(rows)
    sums = []
    for row in rows:
        sumRow = 0
        for i in row:
            sumRow += i
        sums.append(sumRow)

    return sums

# maybe move this to separate file?
# deprecated; propogates off-by-1 errors in ~0.10% of test cases
# leading to bad data (use math.comb instead)
def fastBinomial(n, k):
    if k > n:
        return 0
    
    product = 1
    for i in range(1, k + 1):
        num = n + 1 - i
        term = num / i
        product *= term

    product = int(product)
    return product

# produce an array of coefficients
# for nth Fibonacci polynomial
def fibCo(n):
    coeffs = []
    for j in range(0, int((n / 2) // 1)):
        coefficient = comb(n - j - 1 , j)
        coeffs.append(coefficient)
        coeffs.append(0)
    if n % 2 == 1:
        coeffs.append(1)
    return coeffs

# produce an array of coefficients
# for nth Gibonacci polynomial (let a = 0)
def gibCo(n):
    fib_n0 = [0] + fibCo(n)
    fib_n1 = fibCo(n + 1)
    coeffs = [sum(x) for x in zip(fib_n0, fib_n1)]

    return coeffs

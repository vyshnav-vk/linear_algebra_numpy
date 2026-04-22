import numpy as np

np.random.seed(1)

# users × movies matrix
ratings = np.random.randint(1, 6, size=(6,5))

print("User-Movie Ratings Matrix:\n")
print(ratings)

print("Shape:", ratings.shape)
print("Dimensions:", ratings.ndim)


# Transpose
transpose = ratings.T
print("\nTranspose:\n", transpose)


# Dot product to find similarity between users
similarity = np.dot(ratings, ratings.T)

print("\nUser Similarity Matrix:\n", similarity)


# Movie similarity
movie_similarity = np.dot(ratings.T, ratings)

print("\nMovie Similarity:\n", movie_similarity)


# Predicting ratings
predicted = np.dot(similarity, ratings)

print("\nPredicted Ratings:\n", predicted)


# User strength (norm)
norms = np.linalg.norm(ratings, axis=1)

print("\nUser norms:", norms)


# Determinant (use square matrix)
square_matrix = ratings[:5, :5]

det = np.linalg.det(square_matrix)

print("\nDeterminant:", det)


# Matrix inverse (safe)
A = np.random.randint(1,5,(5,5))

# add identity to avoid singular matrix
A = A + np.eye(5)

inverse = np.linalg.inv(A)

print("\nMatrix:\n",A)
print("\nInverse:\n",inverse)


# Eigen values and eigen vectors
eigenvalues, eigenvectors = np.linalg.eig(movie_similarity)

print("\nEigenvalues:\n", eigenvalues)
print("\nEigenvectors:\n", eigenvectors)


# Solve linear equations
A = np.random.randint(1,10,(3,3))
b = np.random.randint(1,10,(3,1))

# make matrix invertible
A = A + np.eye(3)

solution = np.linalg.solve(A,b)

print("\nSolution:\n", solution)


# SVD decomposition
U, S, V = np.linalg.svd(ratings)

print("\nU:\n",U)
print("\nS:\n",S)
print("\nV:\n",V)


# Final Outputs
print("\nUser Similarity:\n", similarity)
print("\nMovie Similarity:\n", movie_similarity)
print("\nPredicted Ratings:\n", predicted)
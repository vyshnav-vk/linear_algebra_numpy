NumPy Linear Algebra Mini Project — Movie Recommendation Analytics
Project Overview

This project demonstrates the use of NumPy Linear Algebra functionalities to build a simple Movie Recommendation Analytics System. A synthetic dataset is generated using NumPy's random module, representing user ratings for different movies. Using linear algebra operations, the project computes user similarity, movie similarity, predicted ratings, eigen analysis, matrix inverse, determinant, and SVD decomposition.

The goal of this project is to showcase how matrix operations can be used in recommendation systems and data analytics.

Dataset Description

The dataset is randomly generated using NumPy:

Rows → Users
Columns → Movies
Values → Ratings (1–5)

Example structure:

Users × Movies Matrix (6 × 5)

User1 → ratings for 5 movies  
User2 → ratings for 5 movies  
...  
User6 → ratings for 5 movies  

Dataset creation:

ratings = np.random.randint(1, 6, size=(6,5))
Features Implemented
1. Dataset Generation
Random rating matrix
Reproducible using seed
Simulates real recommendation data
2. Matrix Transpose

Used to convert:

User-based view → Movie-based view
ratings.T
3. User Similarity Matrix

Computed using dot product

similarity = np.dot(ratings, ratings.T)

This identifies:

Users with similar preferences
4. Movie Similarity Matrix

Computed as:

movie_similarity = np.dot(ratings.T, ratings)

This identifies:

Similar movies
5. Rating Prediction

Predicted ratings computed using matrix multiplication

predicted = np.dot(similarity, ratings)

Used in:

Recommendation systems
6. Vector Norm (User Strength)
np.linalg.norm(ratings, axis=1)

Used to:

Measure user activity level
7. Determinant Calculation
np.linalg.det(square_matrix)

Used to:

Check matrix stability
Determine invertibility
8. Matrix Inverse
np.linalg.inv(A)

Used in:

Linear algebra solving
ML optimization
9. Eigenvalues & Eigenvectors
np.linalg.eig(movie_similarity)

Used to:

Find dominant movie features
Dimensionality reduction
10. Solving Linear Equations
np.linalg.solve(A,b)

Solves:

Ax = b
11. Singular Value Decomposition (SVD)
np.linalg.svd(ratings)

Used in:

Recommendation systems
PCA
Dimensionality reduction
Linear Algebra Concepts Used
Matrix multiplication
Dot product
Transpose
Determinant
Matrix inverse
Eigen values
Eigen vectors
Norm
Linear equation solving
SVD decomposition
Project Workflow
Random Dataset
        ↓
User-Movie Matrix
        ↓
Transpose
        ↓
User Similarity Matrix
        ↓
Movie Similarity Matrix
        ↓
Predicted Ratings
        ↓
Linear Algebra Analysis
        ↓
Eigen / SVD / Inverse
Insights from Project
User Similarity
High values → similar users
Used for collaborative filtering
Movie Similarity
High values → similar movies
Used for recommendation
Predicted Ratings
Predicts unseen ratings
Suggests best movies
Eigenvalues
Identify dominant patterns
Feature extraction
Norm
Shows active users
SVD
Reduces dimensionality
Improves recommendation
Requirements
Python 3.x
NumPy

Install:

pip install numpy
How to Run
python project.py
Sample Output
User similarity matrix
Movie similarity matrix
Predicted ratings
Eigen values
Matrix inverse
Determinant
SVD decomposition
Applications

This project can be extended to:

Movie recommendation system
Product recommendation
Netflix-style recommender
Collaborative filtering
PCA-based dimensionality reduction
Machine learning preprocessing

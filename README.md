# 📊 Clustering Algorithms – Numerical Linear Algebra Project

## 📝 Project Overview

This project implements and compares three clustering algorithms—K-Means, DBSCAN, and Affinity Propagation—using different distance norms. The goal is to analyze how norm choice and algorithm design influence clustering behavior on practical datasets.

The project applies clustering to student meal selection data and Georgian regional climate data, linking Numerical Linear Algebra concepts with unsupervised learning.

## 🚀 Key Features

• K-Means implementation from scratch with configurable norms  
• DBSCAN clustering using Manhattan (L1) distance  
• Affinity Propagation using Chebyshev (L∞) similarity  
• Feature scaling with standardization  
• Cluster analysis and algorithm comparison  
• Visualizations of clustering results and convergence

## 🛠 Tech Stack

**Language:** Python  
**Libraries:** NumPy, Pandas, Matplotlib, Scikit-learn

## 🧮 Mathematical Background

The project is based on distance-based clustering methods.

K-Means minimizes within-cluster distances using the Euclidean norm (L2).  
DBSCAN groups points based on density using the Manhattan norm (L1).  
Affinity Propagation identifies clusters through similarity propagation using the Chebyshev norm (L∞).

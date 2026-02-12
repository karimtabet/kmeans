package dev.tabet.kmeans;

/**
 * Holds the result of a k-means clustering run.
 *
 * @param centroids  the final centroid positions, shape [k][dimensions]
 * @param labels     the classification label assigned to each centroid
 * @param iterations number of iterations until convergence
 */
public record ClusterResult(double[][] centroids, int[] labels, int iterations) {
}

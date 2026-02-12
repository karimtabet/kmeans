package dev.tabet.kmeans;

/**
 * Pure k-means clustering algorithm, free of I/O concerns.
 * <p>
 * Training data is expected as a 2D array where each row has
 * {@code dimensions} attribute columns followed by one classification label column.
 * Test data has only the attribute columns.
 */
public class KMeans {

    private static final double CONVERGENCE_THRESHOLD = 1e-9;

    /**
     * Fits k centroids to the given training data and assigns classification labels
     * via majority vote.
     *
     * @param trainingData 2D array where each row is [attr0, attr1, ..., attrN, label]
     * @param k            number of centroids
     * @return a {@link ClusterResult} with converged centroids and their labels
     * @throws IllegalArgumentException if k is out of range
     */
    public ClusterResult fit(double[][] trainingData, int k) {
        if (k < 1 || k > trainingData.length) {
            throw new IllegalArgumentException(
                    "k must be between 1 and the number of training data points (%d), got %d"
                            .formatted(trainingData.length, k));
        }

        int cols = trainingData[0].length;
        int dims = cols - 1;

        // Initialise centroids with the first k data points (attributes only)
        double[][] centroids = new double[k][dims];
        for (int i = 0; i < k; i++) {
            System.arraycopy(trainingData[i], 0, centroids[i], 0, dims);
        }

        int iterations = 0;
        boolean converged = false;

        while (!converged) {
            iterations++;
            double[][] newCentroids = new double[k][dims];
            int[] counts = new int[k];

            // Assign each training point to the nearest centroid and accumulate sums
            for (double[] row : trainingData) {
                int closest = closestCentroid(row, centroids, dims);
                for (int j = 0; j < dims; j++) {
                    newCentroids[closest][j] += row[j];
                }
                counts[closest]++;
            }

            // Compute new centroid means; preserve old position if a cluster has no members
            for (int i = 0; i < k; i++) {
                if (counts[i] == 0) {
                    System.arraycopy(centroids[i], 0, newCentroids[i], 0, dims);
                } else {
                    for (int j = 0; j < dims; j++) {
                        newCentroids[i][j] /= counts[i];
                    }
                }
            }

            converged = hasConverged(centroids, newCentroids, dims);
            centroids = newCentroids;
        }

        int[] labels = assignLabels(trainingData, centroids, dims);
        return new ClusterResult(centroids, labels, iterations);
    }

    /**
     * Predicts classification labels for unlabelled test data using a fitted model.
     *
     * @param testData 2D array of attribute-only rows
     * @param result   a {@link ClusterResult} from a previous {@link #fit} call
     * @return an array of predicted labels, one per test row
     */
    public int[] predict(double[][] testData, ClusterResult result) {
        double[][] centroids = result.centroids();
        int[] labels = result.labels();
        int dims = centroids[0].length;

        int[] predictions = new int[testData.length];
        for (int i = 0; i < testData.length; i++) {
            int closest = closestCentroid(testData[i], centroids, dims);
            predictions[i] = labels[closest];
        }
        return predictions;
    }

    /**
     * Euclidean distance between two points over the given number of dimensions.
     */
    static double distance(double[] a, double[] b, int dims) {
        double sum = 0.0;
        for (int i = 0; i < dims; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return Math.sqrt(sum);
    }

    /**
     * Returns the index of the centroid closest to the given point.
     */
    static int closestCentroid(double[] point, double[][] centroids, int dims) {
        double minDist = Double.MAX_VALUE;
        int closest = 0;
        for (int i = 0; i < centroids.length; i++) {
            double d = distance(point, centroids[i], dims);
            if (d < minDist) {
                minDist = d;
                closest = i;
            }
        }
        return closest;
    }

    private boolean hasConverged(double[][] old, double[][] current, int dims) {
        for (int i = 0; i < old.length; i++) {
            for (int j = 0; j < dims; j++) {
                if (Math.abs(old[i][j] - current[i][j]) > CONVERGENCE_THRESHOLD) {
                    return false;
                }
            }
        }
        return true;
    }

    private int[] assignLabels(double[][] trainingData, double[][] centroids, int dims) {
        int k = centroids.length;
        int labelCol = trainingData[0].length - 1;
        int[] labels = new int[k];
        int[] positive = new int[k];
        int[] negative = new int[k];

        for (double[] row : trainingData) {
            int closest = closestCentroid(row, centroids, dims);
            if ((int) row[labelCol] == 1) {
                positive[closest]++;
            } else {
                negative[closest]++;
            }
        }

        for (int i = 0; i < k; i++) {
            labels[i] = positive[i] > negative[i] ? 1 : 0;
        }
        return labels;
    }
}

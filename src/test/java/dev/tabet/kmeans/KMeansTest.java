package dev.tabet.kmeans;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.*;

class KMeansTest {

    private final KMeans kmeans = new KMeans();

    // ---- distance ----

    @Test
    void distanceIdenticalPointsIsZero() {
        double[] a = {1.0, 2.0, 3.0};
        assertEquals(0.0, KMeans.distance(a, a, 3));
    }

    @ParameterizedTest
    @CsvSource({
            "0, 0, 3, 4, 5.0",
            "1, 1, 4, 5, 5.0",
            "0, 0, 1, 0, 1.0",
            "0, 0, 0, 0, 0.0",
    })
    void distanceKnownValues(double x1, double y1, double x2, double y2, double expected) {
        assertEquals(expected, KMeans.distance(new double[]{x1, y1}, new double[]{x2, y2}, 2), 1e-9);
    }

    @Test
    void distanceIsSymmetric() {
        double[] a = {1.0, 2.0, 3.0};
        double[] b = {4.0, 6.0, 8.0};
        assertEquals(KMeans.distance(a, b, 3), KMeans.distance(b, a, 3));
    }

    @Test
    void distanceOnlyUsesSpecifiedDimensions() {
        double[] a = {1.0, 2.0, 100.0};
        double[] b = {1.0, 2.0, 200.0};
        // With dims=2, the third element should be ignored
        assertEquals(0.0, KMeans.distance(a, b, 2));
    }

    // ---- closestCentroid ----

    @Test
    void closestCentroidReturnsNearestIndex() {
        double[][] centroids = {{0, 0}, {10, 10}, {5, 5}};
        assertEquals(0, KMeans.closestCentroid(new double[]{1, 1}, centroids, 2));
        assertEquals(1, KMeans.closestCentroid(new double[]{9, 9}, centroids, 2));
        assertEquals(2, KMeans.closestCentroid(new double[]{5, 6}, centroids, 2));
    }

    @Test
    void closestCentroidSingleCentroid() {
        double[][] centroids = {{5, 5}};
        assertEquals(0, KMeans.closestCentroid(new double[]{100, 100}, centroids, 2));
    }

    // ---- fit ----

    @Test
    void fitTriviallySeparableData() {
        double[][] training = {
                {0.0, 0.0, 0},
                {0.1, 0.1, 0},
                {0.2, 0.0, 0},
                {10.0, 10.0, 1},
                {10.1, 10.1, 1},
                {10.2, 10.0, 1},
        };

        ClusterResult result = kmeans.fit(training, 2);

        assertNotNull(result);
        assertEquals(2, result.centroids().length);
        assertEquals(2, result.labels().length);
        assertTrue(result.iterations() > 0);

        // Both labels 0 and 1 should be present
        int sum = 0;
        for (int l : result.labels()) sum += l;
        assertEquals(1, sum, "One cluster should be labelled 0, the other 1");
    }

    @Test
    void fitSingleCentroidConvergesToMean() {
        double[][] training = {
                {1.0, 2.0, 1},
                {3.0, 4.0, 0},
                {5.0, 6.0, 1},
        };

        ClusterResult result = kmeans.fit(training, 1);

        assertEquals(1, result.centroids().length);
        assertEquals(3.0, result.centroids()[0][0], 1e-9);
        assertEquals(4.0, result.centroids()[0][1], 1e-9);
    }

    @Test
    void fitKEqualsN() {
        double[][] training = {
                {1.0, 0},
                {2.0, 1},
                {3.0, 0},
        };

        ClusterResult result = kmeans.fit(training, 3);
        assertEquals(3, result.centroids().length);
        // Each centroid should converge to its single data point
        assertEquals(1.0, result.centroids()[0][0], 1e-9);
        assertEquals(2.0, result.centroids()[1][0], 1e-9);
        assertEquals(3.0, result.centroids()[2][0], 1e-9);
    }

    @Test
    void fitRejectsKZero() {
        double[][] training = {{1.0, 0}, {2.0, 1}};
        assertThrows(IllegalArgumentException.class, () -> kmeans.fit(training, 0));
    }

    @Test
    void fitRejectsKGreaterThanN() {
        double[][] training = {{1.0, 0}, {2.0, 1}};
        assertThrows(IllegalArgumentException.class, () -> kmeans.fit(training, 3));
    }

    @Test
    void fitRejectsNegativeK() {
        double[][] training = {{1.0, 0}};
        assertThrows(IllegalArgumentException.class, () -> kmeans.fit(training, -1));
    }

    // ---- predict ----

    @Test
    void predictAssignsLabelsFromFit() {
        double[][] training = {
                {0.0, 0.0, 0},
                {0.1, 0.1, 0},
                {10.0, 10.0, 1},
                {10.1, 10.1, 1},
        };

        ClusterResult result = kmeans.fit(training, 2);
        int[] predictions = kmeans.predict(new double[][]{{0.05, 0.05}, {10.05, 10.05}}, result);

        assertEquals(2, predictions.length);
        assertEquals(0, predictions[0]);
        assertEquals(1, predictions[1]);
    }

    @Test
    void predictEmptyTestData() {
        double[][] training = {
                {1.0, 2.0, 0},
                {3.0, 4.0, 1},
        };
        ClusterResult result = kmeans.fit(training, 2);
        int[] predictions = kmeans.predict(new double[0][], result);
        assertEquals(0, predictions.length);
    }

    // ---- convergence properties ----

    @Test
    void centroidIsMeanOfClusterMembers() {
        double[][] training = {
                {0.0, 0.0, 0},
                {2.0, 0.0, 0},
                {0.0, 2.0, 0},
                {2.0, 2.0, 0},
        };

        ClusterResult result = kmeans.fit(training, 1);
        assertEquals(1.0, result.centroids()[0][0], 1e-9);
        assertEquals(1.0, result.centroids()[0][1], 1e-9);
    }

    @Test
    void everyPointIsClosestToItsAssignedCentroid() {
        double[][] training = {
                {0.0, 0.0, 0},
                {0.1, 0.1, 0},
                {0.2, 0.0, 0},
                {10.0, 10.0, 1},
                {10.1, 10.1, 1},
                {10.2, 10.0, 1},
        };

        ClusterResult result = kmeans.fit(training, 2);
        double[][] centroids = result.centroids();

        for (double[] row : training) {
            int closest = KMeans.closestCentroid(row, centroids, 2);
            double closestDist = KMeans.distance(row, centroids[closest], 2);
            for (int c = 0; c < centroids.length; c++) {
                assertTrue(closestDist <= KMeans.distance(row, centroids[c], 2) + 1e-9,
                        "Point should be closest to its assigned centroid");
            }
        }
    }

    @Test
    void fitIsIdempotentOnSameData() {
        double[][] training = {
                {0.0, 0.0, 0},
                {1.0, 1.0, 0},
                {10.0, 10.0, 1},
                {11.0, 11.0, 1},
        };

        ClusterResult r1 = kmeans.fit(training, 2);
        ClusterResult r2 = kmeans.fit(training, 2);

        assertEquals(r1.iterations(), r2.iterations());
        assertArrayEquals(r1.labels(), r2.labels());
        for (int i = 0; i < r1.centroids().length; i++) {
            assertArrayEquals(r1.centroids()[i], r2.centroids()[i], 1e-9);
        }
    }
}

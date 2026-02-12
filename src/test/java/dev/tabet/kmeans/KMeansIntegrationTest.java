package dev.tabet.kmeans;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;

class KMeansIntegrationTest {

    @Test
    void classifyWithEightCentroids() throws IOException {
        double[][] training = DataLoader.load(Path.of("src/main/resources/classifieddata.txt"));
        double[][] test = DataLoader.load(Path.of("src/main/resources/unclassifieddata.txt"));

        KMeans kmeans = new KMeans();
        ClusterResult result = kmeans.fit(training, 8);
        int[] predictions = kmeans.predict(test, result);

        String[] expectedLines = Files.readString(
                Path.of("src/test/resources/expected_output_8_centroids.txt"))
                .strip()
                .split("\\R");

        assertEquals(expectedLines.length, predictions.length);
        for (int i = 0; i < predictions.length; i++) {
            assertEquals(Integer.parseInt(expectedLines[i].trim()), predictions[i],
                    "Prediction mismatch at index " + i);
        }
    }
}

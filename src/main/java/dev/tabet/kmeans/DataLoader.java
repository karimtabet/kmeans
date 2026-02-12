package dev.tabet.kmeans;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Loads whitespace-delimited numeric data from text files.
 */
public final class DataLoader {

    private DataLoader() {
    }

    /**
     * Reads a data file where each line contains whitespace-separated double values.
     * Dynamically determines array dimensions from the file contents.
     *
     * @param path path to the data file
     * @return a 2D array of parsed values
     * @throws IOException if the file cannot be read or parsed
     */
    public static double[][] load(Path path) throws IOException {
        List<double[]> rows = new ArrayList<>();
        try (BufferedReader br = Files.newBufferedReader(path)) {
            String line;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) {
                    continue;
                }
                String[] tokens = line.split("\\s+");
                double[] row = new double[tokens.length];
                for (int i = 0; i < tokens.length; i++) {
                    row[i] = Double.parseDouble(tokens[i]);
                }
                rows.add(row);
            }
        }
        return rows.toArray(double[][]::new);
    }
}

package dev.tabet.kmeans;

import picocli.CommandLine;
import picocli.CommandLine.Command;
import picocli.CommandLine.Option;
import picocli.CommandLine.Parameters;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Path;
import java.util.concurrent.Callable;

/**
 * CLI entry point for the k-means clustering tool.
 *
 * <p>Usage examples:
 * <pre>
 *   kmeans -k 8 training.txt
 *   kmeans -k 8 training.txt -t test.txt -o predictions.txt
 * </pre>
 */
@Command(
        name = "kmeans",
        description = "K-Means clustering on labelled training data to classify unlabelled test data.",
        mixinStandardHelpOptions = true,
        version = "kmeans 2.0")
public class KMeansCommand implements Callable<Integer> {

    @Parameters(index = "0", description = "Path to the labelled training data file.")
    private Path trainingFile;

    @Option(names = {"-k", "--centroids"}, required = true,
            description = "Number of centroids (clusters).")
    private int k;

    @Option(names = {"-t", "--test"},
            description = "Path to the unlabelled test data file to classify.")
    private Path testFile;

    @Option(names = {"-o", "--output"}, defaultValue = "output.txt",
            description = "Output file for predictions (default: ${DEFAULT-VALUE}).")
    private Path outputFile;

    @Override
    public Integer call() throws IOException {
        double[][] trainingData = DataLoader.load(trainingFile);

        KMeans kmeans = new KMeans();
        ClusterResult result = kmeans.fit(trainingData, k);

        System.out.printf("Converged after %d iteration(s) with %d centroid(s).%n",
                result.iterations(), k);

        if (testFile != null) {
            double[][] testData = DataLoader.load(testFile);
            int[] predictions = kmeans.predict(testData, result);
            writePredictions(predictions);
            System.out.printf("Classified %d data points. Output written to %s%n",
                    predictions.length, outputFile);
        }

        return 0;
    }

    private void writePredictions(int[] predictions) throws IOException {
        try (PrintWriter pw = new PrintWriter(outputFile.toFile())) {
            for (int label : predictions) {
                pw.println(label);
            }
        }
    }

    public static void main(String[] args) {
        int exitCode = new CommandLine(new KMeansCommand()).execute(args);
        System.exit(exitCode);
    }
}

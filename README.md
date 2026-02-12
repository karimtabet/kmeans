# KMeans

An implementation of [k-means clustering](https://en.wikipedia.org/wiki/K-means_clustering) in Java.
Given a set of labelled training data, the algorithm partitions observations into *k* clusters
and uses majority-vote labelling to classify unlabelled test data.

![test workflow](https://github.com/karimtabet/K-Means/actions/workflows/test.yml/badge.svg) ![codeql workflow](https://github.com/karimtabet/kmeans/actions/workflows/codeql-analysis.yml/badge.svg) ![issues](https://img.shields.io/github/issues/karimtabet/kmeans) ![forks](https://img.shields.io/github/forks/karimtabet/kmeans) ![stars](https://img.shields.io/github/stars/karimtabet/kmeans) ![license](https://img.shields.io/github/license/karimtabet/kmeans)

## Requirements

- Java 21+
- Maven 3.8+

## Quick start

Build:

```bash
mvn clean package
```

Run with the bundled data:

```bash
java -jar target/kmeans-2.0-SNAPSHOT.jar \
  -k 8 \
  src/main/resources/classifieddata.txt \
  -t src/main/resources/unclassifieddata.txt
```

Or via Maven:

```bash
mvn compile exec:java -Dexec.args="-k 8 src/main/resources/classifieddata.txt -t src/main/resources/unclassifieddata.txt"
```

## CLI usage

```
Usage: kmeans [-hV] -k=<k> [-t=<testFile>] [-o=<outputFile>] <trainingFile>

K-Means clustering on labelled training data to classify unlabelled test data.

      <trainingFile>   Path to the labelled training data file.
  -k, --centroids=<k>  Number of centroids (clusters).
  -t, --test=<testFile> Path to the unlabelled test data file to classify.
  -o, --output=<outputFile>
                        Output file for predictions (default: output.txt).
  -h, --help           Show this help message and exit.
  -V, --version        Print version information and exit.
```

## Using as a library

The algorithm is decoupled from I/O and can be used programmatically:

```java
import dev.tabet.kmeans.*;

double[][] training = DataLoader.load(Path.of("training.txt"));
double[][] test     = DataLoader.load(Path.of("test.txt"));

KMeans kmeans = new KMeans();
ClusterResult result = kmeans.fit(training, 8);
int[] predictions = kmeans.predict(test, result);
```

## Data format

Input files contain whitespace-separated decimal values, one observation per line.

**Training data** — each row has *n* attribute columns followed by a classification label (0 or 1):

```
0.946 0.579 0.108 0.809 0.339 0.448 0
0.562 0.857 0.993 0.286 0.426 0.708 1
```

**Test data** — attribute columns only (no label):

```
0.414 0.614 0.962 0.226 0.808 0.026
0.598 0.294 0.739 0.442 0.850 0.135
```

## Tests

```bash
mvn clean test
```

## Project structure

```
src/main/java/dev/tabet/kmeans/
├── KMeans.java          # Pure clustering algorithm
├── ClusterResult.java   # Result record (centroids, labels, iterations)
├── DataLoader.java      # File I/O utility
└── KMeansCommand.java   # Picocli CLI entry point

src/test/java/dev/tabet/kmeans/
├── KMeansTest.java              # Algorithm unit tests
├── DataLoaderTest.java          # Data loading tests
└── KMeansIntegrationTest.java   # End-to-end regression test
```

## License

[MIT](LICENSE.md)

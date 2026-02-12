package dev.tabet.kmeans;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

class DataLoaderTest {

    @Test
    void loadParsesWhitespaceSeparatedValues(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("data.txt");
        Files.writeString(file, """
                1.0 2.0 3.0
                4.0 5.0 6.0
                """);

        double[][] data = DataLoader.load(file);
        assertEquals(2, data.length);
        assertArrayEquals(new double[]{1.0, 2.0, 3.0}, data[0]);
        assertArrayEquals(new double[]{4.0, 5.0, 6.0}, data[1]);
    }

    @Test
    void loadSkipsBlankLines(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("data.txt");
        Files.writeString(file, """
                1.0 2.0

                3.0 4.0
                """);

        double[][] data = DataLoader.load(file);
        assertEquals(2, data.length);
    }

    @Test
    void loadHandlesSingleRow(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("data.txt");
        Files.writeString(file, "1.5 2.5\n");

        double[][] data = DataLoader.load(file);
        assertEquals(1, data.length);
        assertArrayEquals(new double[]{1.5, 2.5}, data[0]);
    }

    @Test
    void loadHandlesTabSeparation(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("data.txt");
        Files.writeString(file, "1.0\t2.0\t3.0\n");

        double[][] data = DataLoader.load(file);
        assertEquals(1, data.length);
        assertArrayEquals(new double[]{1.0, 2.0, 3.0}, data[0]);
    }

    @Test
    void loadEmptyFileReturnsEmptyArray(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("empty.txt");
        Files.writeString(file, "");

        double[][] data = DataLoader.load(file);
        assertEquals(0, data.length);
    }

    @Test
    void loadThrowsOnMissingFile() {
        assertThrows(IOException.class, () -> DataLoader.load(Path.of("nonexistent.txt")));
    }

    @Test
    void loadClassifiedDataHasExpectedShape() throws IOException {
        double[][] data = DataLoader.load(Path.of("src/main/resources/classifieddata.txt"));
        assertEquals(265, data.length);
        assertEquals(7, data[0].length);
    }

    @Test
    void loadUnclassifiedDataHasExpectedShape() throws IOException {
        double[][] data = DataLoader.load(Path.of("src/main/resources/unclassifieddata.txt"));
        assertEquals(100, data.length);
        assertEquals(6, data[0].length);
    }
}

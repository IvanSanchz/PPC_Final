#include <iostream>
#include <vector>
#include <fstream>
#include <omp.h>

const int WIDTH = 7680;
const int HEIGHT = 4320;
const int MAX_ITER = 256;

struct Pixel { unsigned char r, g, b; };

void generarMandelbrot(std::vector<Pixel>& imagen) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < HEIGHT; ++y) {
        for (int x = 0; x < WIDTH; ++x) {
            double cx = (x - WIDTH / 2.0) * 4.0 / WIDTH;
            double cy = (y - HEIGHT / 2.0) * 4.0 / WIDTH;
            double zx = 0, zy = 0;
            int iter = 0;

            while (zx * zx + zy * zy < 4.0 && iter < MAX_ITER) {
                double tmp = zx * zx - zy * zy + cx;
                zy = 2.0 * zx * zy + cy;
                zx = tmp;
                iter++;
            }

            int idx = y * WIDTH + x;
            imagen[idx].r = (iter == MAX_ITER) ? 0 : (iter * 9) % 256;
            imagen[idx].g = (iter == MAX_ITER) ? 0 : (iter * 5) % 256;
            imagen[idx].b = (iter == MAX_ITER) ? 0 : (iter * 11) % 256;
        }
    }
}

void aplicarFiltroGaussiano(const std::vector<Pixel>& entrada, std::vector<Pixel>& salida) {
    int kernel[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};
    int kernelWeight = 16;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 1; y < HEIGHT - 1; ++y) {
        for (int x = 1; x < WIDTH - 1; ++x) {
            int r = 0, g = 0, b = 0;

            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    int pixelIdx = (y + ky) * WIDTH + (x + kx);
                    int weight = kernel[ky + 1][kx + 1];
                    r += entrada[pixelIdx].r * weight;
                    g += entrada[pixelIdx].g * weight;
                    b += entrada[pixelIdx].b * weight;
                }
            }

            int idx = y * WIDTH + x;
            salida[idx].r = r / kernelWeight;
            salida[idx].g = g / kernelWeight;
            salida[idx].b = b / kernelWeight;
        }
    }
}

void guardarPPM(const std::vector<Pixel>& imagen, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    file << "P6\n" << WIDTH << " " << HEIGHT << "\n255\n";
    for (const auto& p : imagen) {
        file << p.r << p.g << p.b;
    }
}

int main() {
    std::vector<Pixel> imagen(WIDTH * HEIGHT);
    std::vector<Pixel> imagenFiltrada(WIDTH * HEIGHT);

    std::cout << "Generando Mandelbrot 8K (Paralelo)..." << std::endl;
    generarMandelbrot(imagen);

    std::cout << "Aplicando desenfoque Gaussiano (Paralelo)..." << std::endl;
    aplicarFiltroGaussiano(imagen, imagenFiltrada);

    std::cout << "Guardando imagen..." << std::endl;
    guardarPPM(imagenFiltrada, "mandelbrot_blur_paralelo.ppm");

    return 0;
}

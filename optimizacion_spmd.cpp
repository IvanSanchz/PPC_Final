#include <iostream>
#include <vector>
#include <fstream>
#include <omp.h>
#include <chrono>

const int WIDTH = 7680;
const int HEIGHT = 4320;
const int MAX_ITER = 256;

struct Pixel { unsigned char r, g, b; };

void generarMandelbrot(std::vector<Pixel>& imagen, int* histograma) {
    #pragma omp parallel for collapse(2) schedule(dynamic, 64) reduction(+:histograma[:MAX_ITER+1])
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

            histograma[iter]++;
        }
    }
}

void aplicarFiltroGaussianoSPMD(const std::vector<Pixel>& entrada, std::vector<Pixel>& salida) {
    int kernel[9] = {1, 2, 1, 2, 4, 2, 1, 2, 1}; 
    int kernelWeight = 16;

    #pragma omp parallel for collapse(2) schedule(guided)
    for (int y = 1; y < HEIGHT - 1; ++y) {
        for (int x = 1; x < WIDTH - 1; ++x) {
            int r = 0, g = 0, b = 0;

            #pragma omp simd reduction(+:r, g, b)
            for (int k = 0; k < 9; ++k) {
                int ky = k / 3 - 1;
                int kx = k % 3 - 1;
                int pixelIdx = (y + ky) * WIDTH + (x + kx);
                int weight = kernel[k];
                
                r += entrada[pixelIdx].r * weight;
                g += entrada[pixelIdx].g * weight;
                b += entrada[pixelIdx].b * weight;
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
    int histograma[MAX_ITER + 1] = {0};

    std::cout << "Generando Mandelbrot 8K..." << std::endl;
    double start_mandel = omp_get_wtime();
    generarMandelbrot(imagen, histograma);
    double end_mandel = omp_get_wtime();
    
    std::cout << "Aplicando Filtro Gaussiano SPMD..." << std::endl;
    double start_filtro = omp_get_wtime();
    aplicarFiltroGaussianoSPMD(imagen, imagenFiltrada);
    double end_filtro = omp_get_wtime();

    std::cout << "--- Tiempos de Ejecución ---" << std::endl;
    std::cout << "Mandelbrot: " << end_mandel - start_mandel << " segundos." << std::endl;
    std::cout << "Filtro SPMD: " << end_filtro - start_filtro << " segundos." << std::endl;
    std::cout << "Tiempo Total: " << (end_mandel - start_mandel) + (end_filtro - start_filtro) << " segundos." << std::endl;

    return 0;
}
